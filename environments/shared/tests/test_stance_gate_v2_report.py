"""The ``hold_quality/v2`` report end to end on a real plant: roll, score, write, judge, publish.

A short floor-truth panel on compsognathus (0.01 s steps, 400 settling
steps followed by 200 scored steps) under a v2 block at the floor map
§5.4 compsognathus bars, through ``build_stance_gate_report`` exactly as the
post-stage pipeline calls it.  The "policy" is scripted -- the checkpoint
loader is stubbed to return a fixed command, and the handoff pair is a pair
of byte files the report digests -- so the panel is real physics, the
recorder is the real recorder, and the verdict is the real gate:

* the zero-action statue (as a policy) classifies clean on every episode and
  passes, with its statue panel rolled separately on the same seeds;
* three scripted hacks do not: a neck held at its limit (only the saturation
  criterion catches it -- the animal keeps standing), a hip rolled out (one
  foot lifted: support, chatter, the settle hop and impact) and every
  actuator saturated (it falls);
* the statue-relative ratios of a checkpoint are taken against a statue
  panel rolled separately, never the checkpoint's own panel;
* the judge (``reporting.gates.evaluate_stage_gate``) certifies the written
  report, and refuses each substitute: no report, a v1-scored report
  labelled v2 (or a v2-scored one labelled v1), other thresholds or settle
  window, another checkpoint, the statue's own report, a checkpoint scored
  with the plant contract waived, another measurement (constants, species,
  schema, registry, step), a statue block that is not a separate zero-action
  panel, a probe, a panel rolled under another task than the stage
  recorded (another ``[env]`` block, same horizon), a stage that records no
  task or horizon, rows on other seeds, a tampered statue reference, and a
  recorded verdict, clean count or clean flag its own rows contradict;
* publication re-derives the verdict from the written panel CSV and binds it
  to the certified pair, the stage's recorded task and this checkout's
  measurement definition, and refuses a recorded reached-horizon or clean
  flag the rows contradict;
* a probe on a v2 stage keeps the v1-shaped report with no recorder, no
  statue panel and no CSV, and the recorder is detached even when the
  rollout raises;
* on the T. rex, whose hold block declares the pad centre-of-pressure
  bar, a pad pushed onto its front edge, flat by every other pad bar, fails
  that bar while the statue rolled in the same report reads under it, and
  the judge re-derives the FAIL; on the compsognathus, whose block declares
  its own, both pads leaned onto their front edges, level and with every
  digit loaded, fail that bar alone in the same way; a report or panel CSV
  recorded before that metric existed keeps its verdict under a block that
  does not declare it and is refused, never failed, under one that does
  (D-D28): by name at publication, and at the judge on its recorded
  thresholds, then by name.
"""

from __future__ import annotations

import copy
import csv
import json
import math
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from environments.shared.config import load_stage_config, save_stage_config
from environments.shared.curriculum.gate_schema import gate_config_view
from environments.shared.curriculum.stance_gate_v2 import STANCE_GATE_V2_KIND, STANCE_V2_REPORT_SCHEMA, StatueReference
from environments.shared.gait.constants import MEASUREMENT_VERSION, measurement_constants, measurement_sha256
from environments.shared.gait.stance_metrics import StanceEpisodeMetrics
from environments.shared.model_id import ModelId
from environments.shared.plant_contract import current_plant_identity
from environments.shared.reporting import evaluate_stage_gate, stance_report
from environments.shared.result_bundle import ResultBundleError, sha256_file
from environments.shared.species_registry import env_class as model_env_class
from environments.shared.task_fingerprint import stage_task_fingerprint

MODEL_ID = ModelId("compsognathus_longipes", "anatomical")
SETTLE_STEPS = 400  # Preserve the four-second settle for this scripted panel at 100 Hz.
HORIZON = SETTLE_STEPS + 200
EPISODES = 3

#: The floor map §5.4 compsognathus criteria, on a 3-episode panel (3/3 bounds at 0.368).
CURRICULUM: dict[str, Any] = {
    "gate_schema_version": 1,
    "gate_kind": STANCE_GATE_V2_KIND,
    "min_eval_episodes": EPISODES,
    "min_clean_hold_lcb": 0.3,
    "settle_steps": SETTLE_STEPS,
    "min_all_feet_support": 0.98,
    "max_touchdown_rate": 0.25,
    "max_window_displacement_m": 0.10,
    "min_foot_load_share": 0.30,
    "max_actuator_saturation_fraction": 0.10,
    "max_settle_airborne_substeps": 0,
    "max_settle_peak_floor_force_bw": 1.5,
    "max_foot_contact_fraction": 0.02,
    "max_phantom_support_fraction": 0.05,
    "max_sole_corner_lift_m": 0.003,
    "min_support_geom_duty": 0.90,
    "min_foot_load_share_statue_ratio": 0.8,
    "min_avg_reward_statue_ratio": 0.6,
}


def _stage_config(**curriculum: Any) -> dict[str, Any]:
    config = copy.deepcopy(load_stage_config(MODEL_ID, 1))
    config["env_kwargs"]["max_episode_steps"] = HORIZON
    config["env_kwargs"]["stance_width_settle_steps"] = SETTLE_STEPS
    config["curriculum_kwargs"] = {**CURRICULUM, **curriculum}
    return config


def _record_stage(stage_dir: Path, config: dict[str, Any] | None = None, *, model_id: ModelId = MODEL_ID) -> str:
    """Write the ``stage_config.json`` / ``task_fingerprint.json`` training writes for *config*; its task digest."""
    config = _stage_config() if config is None else config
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
    calls = {"n": 0}

    def predict(_obs: np.ndarray) -> np.ndarray:
        calls["n"] += 1
        if raise_at is not None and calls["n"] >= raise_at:
            raise RuntimeError("the scripted policy failed mid-episode")
        return command

    return predict


def _report(
    monkeypatch: Any, stage_dir: Path, command: Any, *, model_id: ModelId = MODEL_ID, **kwargs: Any
) -> dict[str, Any]:
    """Score *command* (an action, or a ``predict`` callable) as the checkpoint in *stage_dir*'s handoff pair."""
    model, vecnorm = _handoff(stage_dir)
    predict = command if callable(command) else _scripted(command)
    monkeypatch.setattr(stance_report, "_load_policy", lambda *a, **k: (predict, "scripted command"))
    return stance_report.build_stance_gate_report(
        model_id,
        1,
        stage_config=kwargs.pop("stage_config", _stage_config()),
        model_path=str(model),
        vecnorm_path=str(vecnorm),
        **kwargs,
    )


class _PostSettleHop:
    """Zero action through the settle, then both legs in phase (knees +a; ankles and hip pitch -a), 10 Hz square wave.

    The 100 Hz version keeps each flight to at most two of five substeps.
    Both feet therefore read as down at every decision. The report calls
    ``reset`` before each episode.
    """

    SIGNS = {"r_knee_act": 1, "l_knee_act": 1, "r_ankle_act": -1, "l_ankle_act": -1, "r_hip_pitch_act": -1,
             "l_hip_pitch_act": -1}  # fmt: skip

    def __init__(self, nu: int, *, settle: int, amplitude: float = 0.15, period: int = 10) -> None:
        env = model_env_class(MODEL_ID)(**_stage_config()["env_kwargs"])
        try:
            self.pattern = np.zeros(nu)
            for name, sign in self.SIGNS.items():
                self.pattern[env.model.actuator(name).id] = sign * amplitude
        finally:
            env.close()
        self.settle, self.period, self.step = settle, period, 0

    def reset(self) -> None:
        self.step = 0

    def __call__(self, _obs: np.ndarray) -> np.ndarray:
        step, self.step = self.step, self.step + 1
        if step < self.settle:
            return np.zeros_like(self.pattern)
        return self.pattern if (step - self.settle) % self.period < self.period / 2 else -self.pattern


@pytest.fixture(scope="module")
def nu() -> int:
    env = model_env_class(MODEL_ID)(**_stage_config()["env_kwargs"])
    try:
        return int(env.action_space.shape[0])
    finally:
        env.close()


@pytest.fixture(scope="module")
def statue(tmp_path_factory: Any, nu: int) -> tuple[Path, dict[str, Any]]:
    """The zero-action statue scored as a policy, written beside its handoff pair as the pipeline writes it."""
    stage_dir = tmp_path_factory.mktemp("stance_v2_stage")
    _record_stage(stage_dir)
    with pytest.MonkeyPatch.context() as monkeypatch:
        report = _report(monkeypatch, stage_dir, np.zeros(nu))
    stance_report.write_stance_gate_report(stage_dir, report)
    return stage_dir, report


def _written(stage_dir: Path) -> dict[str, Any]:
    report: dict[str, Any] = json.loads((stage_dir / "hold_gate_report.json").read_text(encoding="utf-8"))
    return report


def _judge(stage_dir: Path, report: Any, **curriculum: Any) -> tuple[bool, list[str]]:
    return evaluate_stage_gate({**CURRICULUM, **curriculum}, {}, stage=1, stance_report=report, stage_dir=stage_dir)


def _keys(row: dict[str, Any]) -> set[str]:
    return {reason.split(":", 1)[0] for reason in row["reasons"]}


def _rehashed(edit: Any) -> Any:
    """*edit* applied to a report's measurement manifest, its digest recomputed -- a forgery, not a slip."""

    def apply(report: dict[str, Any]) -> None:
        edit(report["measurement"])
        report["measurement_sha256"] = measurement_sha256(report["measurement"])

    return apply


# ── the statue, and the scripted hacks ───────────────────────────────────────


class TestThePanel:
    def test_the_statue_classifies_clean_on_every_episode_and_passes(self, statue):
        stage_dir, report = statue
        assert report["passed"] is True and report["failures"] == []
        # Its pads are boxes, so their fore-aft centre of pressure is measured, and the text report lists it
        # as a report-only reading under a block that does not gate it.
        assert all(0.0 < row["max_sole_cop_fore_aft"] < 1.0 for row in report["episode_evidence"])
        text = (stage_dir / "hold_gate_report.txt").read_text()
        assert "pad CoP fore-aft (|.| / half-length)" in text
        # The compsognathus declares no support span, so it has no whole-foot reading and the report lists none.
        assert all(math.isnan(row["max_foot_cop_fore_aft"]) for row in report["episode_evidence"])
        assert "foot CoP fore-aft (|.| / half-span)" not in text
        # So is the window hop pair, which this block does not declare either.
        assert "window substeps with no loaded feet" in text and "window peak floor force (BW)" in text
        assert report["result"]["n_clean"] == EPISODES == report["result"]["n_episodes"]
        assert [row["clean"] for row in report["episode_evidence"]] == [True] * EPISODES
        assert [row["seed"] for row in report["episode_evidence"]] == [3042, 3043, 3044]
        # Its statue panel was rolled separately (the policy is a checkpoint here) and agrees with it.
        assert report["statue"]["reused_policy_panel"] is False
        assert report["statue"]["reference"]["n_full_horizon"] == EPISODES
        assert report["statue"]["reference"]["foot_load_share"] == pytest.approx([0.5, 0.5], abs=0.01)
        assert report["result"]["statue_mean_reward"] == pytest.approx(report["metrics"]["reward_mean"])

    def test_the_report_records_what_scored_it(self, statue):
        stage_dir, report = statue
        # Re-pinned from /v3 to /v5 when the report began naming the embodiment (decision D-D33); /v6 since decision
        # D-D82 renamed the family (R3).
        assert report["schema"] == STANCE_V2_REPORT_SCHEMA == "mesozoic.hold-gate-report/v6"
        assert report["gate_kind"] == report["scored_gate_kind"] == STANCE_GATE_V2_KIND
        # The task the panel rolled is the one training records for this stage config.
        assert report["task_sha256"] == json.loads((stage_dir / "task_fingerprint.json").read_text())["task_sha256"]
        assert report["checkpoint_plant_validated"] is True
        assert report["thresholds"] == gate_config_view(CURRICULUM)["thresholds"]
        assert report["thresholds"]["settle_steps"] == SETTLE_STEPS
        assert report["measurement"]["constants"] == measurement_constants()
        assert ModelId.from_record(report["measurement"]) == MODEL_ID and report["measurement"]["frame_skip"] == 5
        assert report["handoff"] == {
            "checkpoint": "robust_best_model.zip",
            "checkpoint_sha256": sha256_file(stage_dir / "models" / "robust_best_model.zip"),
            "normalization_sha256": sha256_file(stage_dir / "models" / "robust_best_model_vecnorm.pkl"),
        }
        text = (stage_dir / "hold_gate_report.txt").read_text(encoding="utf-8")
        assert "GATE: PASS" in text and "NOTE" not in text
        assert "max_actuator_saturation_fraction" in text and "statue reference" in text

    def test_the_written_report_round_trips_every_metric_exactly(self, statue):
        """JSON writes NaN as null and from_row reads null back as NaN; every other value is bit-exact."""
        stage_dir, report = statue

        def same(a: Any, b: Any) -> bool:
            if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
                return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
            if isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b):
                return True
            return bool(a == b)

        for live, written in zip(report["episode_evidence"], _written(stage_dir)["episode_evidence"]):
            expected = StanceEpisodeMetrics.from_row(live).as_row()
            actual = StanceEpisodeMetrics.from_row(written).as_row()
            assert expected.keys() == actual.keys()
            assert all(same(expected[key], actual[key]) for key in expected), [
                key for key in expected if not same(expected[key], actual[key])
            ]

    @pytest.mark.parametrize(
        ("hack", "expected"),
        [
            ("neck_at_limit", {"max_actuator_saturation_fraction"}),
            ("hip_rolled_out", {"min_all_feet_support", "max_touchdown_rate", "max_settle_peak_floor_force_bw"}),
            ("all_saturated", {"horizon", "max_actuator_saturation_fraction"}),
        ],
    )
    def test_a_scripted_hack_is_not_clean(self, tmp_path, monkeypatch, nu, statue, hack, expected):
        """...and its statue-relative ratios are taken against the STATUE's panel, rolled separately.

        Both panels go through the recorder, and the statue reference is the
        statue fixture's to the bit (same env, seeds and recorder): were the
        hack's own panel reused as its statue, every ratio would be 1 and the
        reference the hack's.
        """
        command = np.zeros(nu)
        policy = command
        if hack == "neck_at_limit":
            command[0] = 1.0  # neck_pitch_act: the animal keeps standing; only the actuation gives it away
        elif hack == "hip_rolled_out":
            command[10] = 1.0  # l_hip_roll_act: one foot swung off the floor
            # Roll in the final second of settling so the impact and subsequent
            # one-foot support are observed in their respective windows.
            policy = _ramped(command, steps=1, horizon=HORIZON, start=SETTLE_STEPS - 100)
        else:
            command[:] = 1.0
        panels: list[bool] = []
        original = stance_report.run_panel

        def counted(*args: Any, **kwargs: Any) -> Any:
            panels.append(bool(kwargs.get("floor_truth")))
            return original(*args, **kwargs)

        monkeypatch.setattr(stance_report, "run_panel", counted)
        report = _report(monkeypatch, tmp_path, policy)
        assert report["passed"] is False and report["result"]["n_clean"] == 0
        for row in report["episode_evidence"]:
            assert row["clean"] is False
            assert expected <= _keys(row), row["reasons"]
        if hack == "hip_rolled_out":
            assert all(row["length"] == HORIZON for row in report["episode_evidence"])
        if hack == "neck_at_limit":
            assert all(_keys(row) == expected for row in report["episode_evidence"])
        assert panels == [True, True]
        assert report["statue"]["reused_policy_panel"] is False
        assert report["statue"]["reference"] == statue[1]["statue"]["reference"]
        assert report["result"]["statue_mean_reward"] != report["result"]["mean_reward"]

    def test_a_post_settle_hop_reads_a_statue_step_by_step_and_fails_the_window_hop_pair(
        self, tmp_path, monkeypatch, nu, statue
    ):
        """Real physics, recorder, gate and judge: the window pair sees what the step-level bars cannot.

        Every leg is down on every window step, with no touchdown and no
        flight, and the settle is the statue's; but both feet leave the floor
        on dozens of window substeps and land at several body weights.
        """
        window = {"max_window_airborne_substeps": 10, "max_window_peak_floor_force_bw": 2.0}
        config = _stage_config(**window)
        _record_stage(tmp_path, config)
        hop = _PostSettleHop(nu, settle=CURRICULUM["settle_steps"])
        model, vecnorm = _handoff(tmp_path)
        monkeypatch.setattr(stance_report, "_load_policy", lambda *a, **k: (hop, "scripted post-settle hop"))
        report = stance_report.build_stance_gate_report(
            MODEL_ID, 1, stage_config=config, model_path=str(model), vecnorm_path=str(vecnorm)
        )
        step_level = {"min_all_feet_support", "max_touchdown_rate", "max_settle_airborne_substeps",
                      "max_settle_peak_floor_force_bw"}  # fmt: skip
        for row in report["episode_evidence"]:
            assert row["length"] == HORIZON
            assert (row["all_feet_support"], row["touchdown_rate"], row["flight_fraction"]) == (1.0, 0.0, 0.0)
            assert row["settle_airborne_substeps"] == 0.0
            assert row["window_airborne_substeps"] > 3 * window["max_window_airborne_substeps"]
            assert row["window_peak_floor_force_bw"] > 1.5 * window["max_window_peak_floor_force_bw"]
            assert set(window) <= _keys(row) and not step_level & _keys(row), row["reasons"]
        assert report["passed"] is False and report["result"]["n_clean"] == 0
        # The statue the same report rolled meets the pair with room: no flight, its own weight on the floor.
        for row in report["statue"]["episode_evidence"]:
            assert row["window_airborne_substeps"] == 0.0 and row["window_peak_floor_force_bw"] < 1.1
        # The judge re-derives the refusal from the written report.
        stance_report.write_stance_gate_report(tmp_path, report)
        passed, reasons = _judge(tmp_path, _written(tmp_path), **window)
        assert passed is False and reasons
        # Undeclared, the pair is no criterion: the same episodes fail only what the rest of the block reads.
        assert all(not set(window) & _keys(row) for row in _reclassified(report, CURRICULUM, horizon=HORIZON))
        # The zero-action statue scored as the checkpoint under the same block passes, and the judge certifies it.
        statue_dir = tmp_path / "statue"
        _record_stage(statue_dir, config)
        model, vecnorm = _handoff(statue_dir)
        monkeypatch.setattr(stance_report, "_load_policy", lambda *a, **k: (_scripted(np.zeros(nu)), "zero"))
        quiet = stance_report.build_stance_gate_report(
            MODEL_ID, 1, stage_config=config, model_path=str(model), vecnorm_path=str(vecnorm)
        )
        assert quiet["passed"] is True and quiet["result"]["n_clean"] == EPISODES
        stance_report.write_stance_gate_report(statue_dir, quiet)
        assert _judge(statue_dir, _written(statue_dir), **window) == (True, [])


def _reclassified(
    report: dict[str, Any], curriculum: dict[str, Any], *, horizon: int, statue: Any = None
) -> list[dict[str, Any]]:
    """*report*'s episode rows with their reasons re-derived under *curriculum* (against *statue*, a
    ``StatueReference``, where the block declares a statue-relative bar)."""
    from environments.shared.curriculum.stance_gate_v2 import StanceV2Thresholds, classify_stance_episode

    thresholds = StanceV2Thresholds.from_curriculum(curriculum)
    rows = []
    for row in report["episode_evidence"]:
        episode = StanceEpisodeMetrics.from_row(row)
        reasons = classify_stance_episode(episode, thresholds, horizon=horizon, statue=statue)
        rows.append({**row, "reasons": list(reasons)})
    return rows


def _without_later_metrics(report: dict[str, Any]) -> dict[str, Any]:
    """*report* as a panel rolled before the later metrics existed recorded it: their keys absent from every row."""
    from environments.shared.gait.stance_metrics import STANCE_METRIC_LATER_FIELDS

    earlier = copy.deepcopy(report)
    for rows in (earlier["episode_evidence"], (earlier.get("statue") or {}).get("episode_evidence") or []):
        for row in rows:
            for name in STANCE_METRIC_LATER_FIELDS:
                row.pop(name, None)
    return earlier


# ── the pad's centre of pressure, on the T. rex and the compsognathus (D-D28) ──

#: The species whose hold block declared ``max_sole_cop_fore_aft`` first (0.80, calibrated on its statue).
TYRANNOSAURUS_REX = ModelId("tyrannosaurus_rex", "anatomical")
TYRANNOSAURUS_REX_HORIZON = 400
#: The original pad experiment used four seconds of settling followed by four scored seconds.
COMPSOGNATHUS_LONGIPES_HORIZON = 800


def _declared_stage_config(model_id: ModelId, horizon: int) -> dict[str, Any]:
    """*species*' hold block on a 3-episode panel at a shortened horizon: every bar it declares but the reward
    floor, which is set for its 1000 steps.

    Scored as the yaw-zero ``hold_quality/v2`` panel this file tests: both holds declare the six-heading
    certificate since D-D32, which classifies each heading's cell under these same bars
    (``test_stance_heading_report.py`` rolls it).
    """
    config = copy.deepcopy(load_stage_config(model_id, 1))
    config["env_kwargs"]["max_episode_steps"] = horizon
    block = {key: value for key, value in config["curriculum_kwargs"].items() if key != "min_avg_reward"}
    config["curriculum_kwargs"] = {
        **block,
        "gate_kind": STANCE_GATE_V2_KIND,
        "min_eval_episodes": EPISODES,
        "min_clean_hold_lcb": 0.3,
    }
    return config


def _tyrannosaurus_rex_stage_config() -> dict[str, Any]:
    return _declared_stage_config(TYRANNOSAURUS_REX, TYRANNOSAURUS_REX_HORIZON)


def _ramped(command: np.ndarray, *, steps: int, horizon: int, start: int = 0) -> Any:
    """Ramp to *command* over *steps* control steps starting at *start* in each full-length episode."""
    calls = {"n": 0}

    def predict(_obs: np.ndarray) -> np.ndarray:
        step = calls["n"] % horizon
        calls["n"] += 1
        return command * min(1.0, max(0.0, (step - start + 1) / steps))

    return predict


class TestThePadCentreOfPressure:
    def test_a_pad_pushed_onto_its_front_edge_fails_the_bar_alone_and_the_statue_reads_under_it(
        self, tmp_path, monkeypatch
    ):
        """Real physics on the current plant (physics r12; the bar was calibrated on r8).

        The left ankle, ramped to -0.095 over the first 300 steps, leans the
        animal onto its right pad's front edge: that pad pitches about a degree
        toe-down, as the r8 seed-44 left foot does, and stays inside the
        block's tilt, corner-lift and contact bars, so the centre-of-pressure
        bar is the one that refuses it; without it every episode is clean.
        The statue the same report rolls reads under the bar, whatever this
        plant's own baseline is.  On r8 -0.075 sufficed (rows 0.864-0.929);
        r9's elliptic cone left 1 of those 3 episodes clean, -0.0825 read
        0.829-1.000 with the corner lift at most 3.8 mm, and -0.085 tripped
        the 4 mm corner-lift bar too.  r10's level tail (D-D44) leaves 1 of
        3 clean at -0.0825 (0.759) and -0.085, a row at 0.806 at -0.0875;
        -0.09 reads 0.829-1.000 with the corner lift at most 3.7 mm, and
        -0.095 trips the corner-lift bar.  r12, whose statue stands 4.6 mm
        further back (the skull's 0.2 kg bite box gone, plant_versions note
        24), leaves 1 of 3 clean at -0.09 (0.789) and a row at 0.812 at
        -0.0925; -0.095 reads 0.836-1.000 with the corner lift at most
        3.6 mm, and -0.0975 trips the corner-lift bar.
        """
        config = _tyrannosaurus_rex_stage_config()
        curriculum = config["curriculum_kwargs"]
        assert curriculum["max_sole_cop_fore_aft"] == 0.80
        _record_stage(tmp_path, config, model_id=TYRANNOSAURUS_REX)
        env = model_env_class(TYRANNOSAURUS_REX)(**config["env_kwargs"])
        try:
            command = np.zeros(int(env.action_space.shape[0]))
            command[env.model.actuator("l_ankle_act").id] = -0.095
        finally:
            env.close()
        predict = _ramped(command, steps=300, horizon=TYRANNOSAURUS_REX_HORIZON)
        report = _report(monkeypatch, tmp_path, predict, model_id=TYRANNOSAURUS_REX, stage_config=config)
        assert report["passed"] is False and report["result"]["n_clean"] == 0
        for row in report["episode_evidence"]:
            assert row["length"] == TYRANNOSAURUS_REX_HORIZON and row["all_feet_support"] == 1.0
            assert row["max_sole_cop_fore_aft"] > 0.82
            assert _keys(row) == {"max_sole_cop_fore_aft"}, row["reasons"]
        statue_rows = report["statue"]["episode_evidence"]
        assert all(row["max_sole_cop_fore_aft"] < curriculum["max_sole_cop_fore_aft"] for row in statue_rows)
        statue = _reclassified({"episode_evidence": statue_rows}, curriculum, horizon=TYRANNOSAURUS_REX_HORIZON)
        assert all(row["reasons"] == [] for row in statue)
        stance_report.write_stance_gate_report(tmp_path, report)
        text = (tmp_path / "hold_gate_report.txt").read_text(encoding="utf-8")
        assert "max_sole_cop_fore_aft" in text and "pad CoP fore-aft" not in text  # gated, so not report-only
        # The whole foot is measured on every episode and reported, never gated: no stage declares its key.
        assert all(math.isfinite(row["max_foot_cop_fore_aft"]) for row in report["episode_evidence"])
        assert "foot CoP fore-aft (|.| / half-span)" in text
        # The T. rex counts post-settle flight toward the rail. The window peak remains report-only.
        assert "episodes end early or fail support, touchdowns, drift, saturation or window airborne substeps)" in text
        assert "max_window_airborne_substeps" in text
        assert "window peak floor force (BW)" in text and "max_window_peak_floor_force_bw" not in text
        # The judge re-derives the FAIL from the rows: the bound fails, nothing is refused.
        passed, reasons = evaluate_stage_gate(
            curriculum, {}, stage=1, stance_report=_written(tmp_path), stage_dir=tmp_path
        )
        assert (passed, reasons) == (False, ["stage 1 clean_stance_lcb 0.0000 < 0.3000 (0/3 episodes clean)"])
        without = {key: value for key, value in curriculum.items() if key != "max_sole_cop_fore_aft"}
        assert all(row["reasons"] == [] for row in _reclassified(report, without, horizon=TYRANNOSAURUS_REX_HORIZON))

    def test_compsognathus_longipes_pads_leaned_onto_their_front_edges_fail_the_bar_alone(
        self, tmp_path, monkeypatch, nu
    ):
        """Use the anatomical Hold thresholds over the original physical interval.

        Both ankle actions, ramped to -0.40 under the soft-cubic map over
        the first 300 steps, lean the animal forward
        onto the front edges of both pads.  The pads stay level and the digits
        loaded, so the tilt, corner-lift, contact and support-geom bars admit
        it on all three tested starts. The
        centre-of-pressure bar is the one that refuses it, and the statue the
        same report rolls reads under it.
        """
        config = _declared_stage_config(MODEL_ID, COMPSOGNATHUS_LONGIPES_HORIZON)
        config["env_kwargs"]["stance_width_settle_steps"] = SETTLE_STEPS
        config["curriculum_kwargs"]["settle_steps"] = SETTLE_STEPS
        curriculum = config["curriculum_kwargs"]
        assert curriculum["max_sole_cop_fore_aft"] == 0.70
        _record_stage(tmp_path, config)
        env = model_env_class(MODEL_ID)(**config["env_kwargs"])
        try:
            command = np.zeros(nu)
            for name in ("r_ankle_act", "l_ankle_act"):
                command[env.model.actuator(name).id] = -0.40
        finally:
            env.close()
        predict = _ramped(command, steps=300, horizon=COMPSOGNATHUS_LONGIPES_HORIZON)
        report = _report(monkeypatch, tmp_path, predict, stage_config=config)
        assert report["passed"] is False and report["result"]["n_clean"] == 0
        for row in report["episode_evidence"]:
            assert row["length"] == COMPSOGNATHUS_LONGIPES_HORIZON and row["all_feet_support"] == 1.0
            assert row["min_support_geom_coverage"] == 1.0 and row["max_sole_tilt_deg"] < 0.1
            assert row["max_sole_cop_fore_aft"] > 0.85
            assert _keys(row) == {"max_sole_cop_fore_aft"}, row["reasons"]
        # The r3 standing control reads 0.273–0.287 on these three starts with the smaller cushion.
        statue_rows = report["statue"]["episode_evidence"]
        assert all(row["max_sole_cop_fore_aft"] < 0.32 for row in statue_rows)
        # The block's foot-share statue ratio reads the statue panel's own reference.
        reference = StatueReference.from_dict(report["statue"]["reference"])
        statue = _reclassified(
            {"episode_evidence": statue_rows}, curriculum, horizon=COMPSOGNATHUS_LONGIPES_HORIZON, statue=reference
        )
        assert all(row["reasons"] == [] for row in statue)
        stance_report.write_stance_gate_report(tmp_path, report)
        text = (tmp_path / "hold_gate_report.txt").read_text(encoding="utf-8")
        # The block gates the window hop pair, so the text lists it with the criteria, not as report-only.
        assert "max_window_peak_floor_force_bw" in text and "window peak floor force (BW)" not in text
        passed, reasons = evaluate_stage_gate(
            curriculum, {}, stage=1, stance_report=_written(tmp_path), stage_dir=tmp_path
        )
        assert (passed, reasons) == (False, ["stage 1 clean_stance_lcb 0.0000 < 0.3000 (0/3 episodes clean)"])
        without = {key: value for key, value in curriculum.items() if key != "max_sole_cop_fore_aft"}
        rederived = _reclassified(report, without, horizon=COMPSOGNATHUS_LONGIPES_HORIZON, statue=reference)
        assert all(row["reasons"] == [] for row in rederived)


# ── the judge ─────────────────────────────────────────────────────────────────


class TestTheJudge:
    def test_it_certifies_the_written_report_by_re_deriving_it(self, statue):
        stage_dir, _ = statue
        assert _judge(stage_dir, _written(stage_dir)) == (True, [])

    @pytest.mark.parametrize(
        ("edit", "message"),
        [
            (lambda r: r.update(scored_gate_kind="hold_quality/v1"), "was scored by 'hold_quality/v1'"),
            (
                # A report scored under the declared kind's name before decision D-D82: refused naming the rename.
                lambda r: r.update(scored_gate_kind="stance_quality/v2"),
                "declares hold_quality/v2 but the hold report was scored by 'stance_quality/v2': gate_kind "
                "'stance_quality/v2' was renamed to 'hold_quality/v2' (decision D-D82); use 'hold_quality/v2' (no "
                "reader accepts both names, so a frozen record declaring the old one cannot be re-judged: retrain "
                "the stage)",
            ),
            (lambda r: r.update(gate_kind="hold_quality/v1"), "records declared gate_kind 'hold_quality/v1'"),
            (lambda r: r.update(schema="mesozoic.stance-gate-report/v2"), "has schema"),
            (lambda r: r.update(filter_actions_hz=5.0), "is a probe"),
            (lambda r: r.update(spawn_yaw={"kind": "spawn_yaw/v1", "yaw_deg": 90.0}), "is a probe (spawn_yaw)"),
            (lambda r: r.update(checkpoint_plant_validated=False), "checkpoint_plant_validated=False"),
            (lambda r: r["measurement"]["constants"].update(contact_threshold_n=0.5), "measured under constants"),
            (lambda r: r["measurement"].update(body_weight_n=1.0), "is not the digest of its own manifest"),
            (
                _rehashed(lambda m: m.update(TYRANNOSAURUS_REX.record())),
                "was measured on tyrannosaurus_rex/anatomical, not compsognathus_longipes/anatomical",
            ),
            (_rehashed(lambda m: m.update(schema="mesozoic.floor-truth-measurement/v0")), "measurement manifest is"),
            (lambda r: r["measurement"].update(registry=None), "support registry entry"),
            (_rehashed(lambda m: m.update(dt=0.02, frame_skip=10)), "was measured at dt 0.02 / frame_skip 10"),
            (lambda r: r["statue"].update(reused_policy_panel=True), "is not a separately rolled one"),
            (
                lambda r: r["statue"].update(policy="robust_best_model.zip"),
                "statue panel scored 'robust_best_model.zip'",
            ),
            (lambda r: r.update(task_sha256="sha256:" + "0" * 64), "but the stage ran task"),
            (lambda r: r.update(passed="yes"), "no boolean verdict"),
            (lambda r: r.update(passed=False), "passed False recorded, True re-derived"),
            (lambda r: r["result"].update(n_clean=2), "2 clean episodes recorded, 3 re-derived"),
            (lambda r: r["handoff"].update(checkpoint_sha256=None), "scored checkpoint None"),
        ],
        ids=[
            "v1-scored",
            "pre-rename-scored",
            "v1-declared",
            "schema",
            "probe",
            "heading-probe",
            "legacy-plant",
            "constants",
            "manifest-digest",
            "species",
            "manifest-schema",
            "registry",
            "step",
            "statue-reused",
            "statue-policy",
            "task",
            "verdict",
            "passed-flipped",
            "n-clean-edited",
            "statue-report",
        ],
    )
    def test_a_report_that_does_not_describe_this_gate_is_refused(self, statue, edit, message):
        stage_dir, _ = statue
        report = _written(stage_dir)
        edit(report)
        passed, failures = _judge(stage_dir, report)
        assert passed is False
        assert any(message in failure for failure in failures), failures

    def test_no_report_is_refused_not_routed_to_the_reward_rail(self, statue):
        stage_dir, _ = statue
        passed, failures = evaluate_stage_gate(
            {**CURRICULUM, "min_avg_reward": 1.0}, {"best_model_reward": 1e9}, stage=1, stage_dir=stage_dir
        )
        assert passed is False and any("no hold gate report was produced" in f for f in failures)

    @pytest.mark.parametrize(
        "change", [{"min_all_feet_support": 0.99}, {"settle_steps": 60}, {"max_sole_tilt_deg": 2.0}]
    )
    def test_a_report_scored_under_other_thresholds_is_refused(self, statue, change):
        stage_dir, _ = statue
        passed, failures = _judge(stage_dir, _written(stage_dir), **change)
        assert passed is False
        assert any("scored under other thresholds" in failure and next(iter(change)) in failure for failure in failures)

    def test_a_report_for_another_checkpoint_or_no_stage_dir_is_refused(self, statue, tmp_path):
        stage_dir, _ = statue
        other = tmp_path / "other"
        shutil.copytree(stage_dir, other)
        (other / "models" / "robust_best_model.zip").write_bytes(b"retrained weights")
        passed, failures = _judge(other, _written(stage_dir))
        assert passed is False and any("not the handoff robust_best_model's" in f for f in failures)
        passed, failures = _judge(None, _written(stage_dir))  # type: ignore[arg-type]
        assert passed is False and any("no stage_dir was given" in f for f in failures)

    def test_a_horizon_other_than_the_stage_ran_is_refused(self, statue, tmp_path):
        stage_dir, _ = statue
        other = tmp_path / "other"
        shutil.copytree(stage_dir, other)
        record = json.loads((other / "stage_config.json").read_text(encoding="utf-8"))
        record["reward_weights"]["max_episode_steps"] = 1000
        (other / "stage_config.json").write_text(json.dumps(record), encoding="utf-8")
        passed, failures = _judge(other, _written(stage_dir))
        assert passed is False and any("the stage ran 1000 steps" in f for f in failures)

    def test_a_stage_that_records_no_task_or_horizon_is_refused_not_skipped(self, statue, tmp_path):
        """The env binding fails closed: an absent record is a refusal, never a check that was not run."""
        stage_dir, _ = statue
        bare = tmp_path / "bare"
        shutil.copytree(stage_dir, bare)
        (bare / "stage_config.json").unlink()
        (bare / "task_fingerprint.json").unlink()
        passed, failures = _judge(bare, _written(stage_dir))
        assert passed is False
        assert any("records no task fingerprint" in f for f in failures), failures
        assert any("stage_config.json is absent or unreadable" in f for f in failures), failures
        # A horizon in env_kwargs is read even when reward_weights omits the key.
        record = json.loads((stage_dir / "stage_config.json").read_text(encoding="utf-8"))
        del record["reward_weights"]["max_episode_steps"]
        record["env_kwargs"] = {"max_episode_steps": 2000}
        (bare / "stage_config.json").write_text(json.dumps(record), encoding="utf-8")
        passed, failures = _judge(bare, _written(stage_dir))
        assert passed is False and any("the stage ran 2000 steps" in f for f in failures), failures

    def test_a_panel_rolled_under_another_env_block_is_refused(self, statue, tmp_path, monkeypatch, nu):
        """The same handoff pair and horizon, rolled with alive_bonus x3 and no reset noise: another task.

        Its rewards are another number (an absolute or statue-relative rail
        then reads another scale), and only the horizon used to be compared.
        """
        stage_dir, _ = statue
        config = _stage_config()
        config["env_kwargs"]["alive_bonus"] = 3.0 * float(config["env_kwargs"]["alive_bonus"])
        config["env_kwargs"]["reset_noise_scale"] = 0.0
        other = tmp_path / "other"
        shutil.copytree(stage_dir, other)
        report = _report(monkeypatch, other, np.zeros(nu), stage_config=config, episodes=1)
        passed, failures = _judge(other, report, min_eval_episodes=1)
        assert passed is False
        assert any("but the stage ran task" in f for f in failures), failures

    def test_a_recorded_verdict_its_own_rows_contradict_is_refused(self, statue):
        """Re-derivation: an edited row turns 3/3 into 2/3 (LCB 0.14 < 0.3) while the report still says PASS."""
        stage_dir, _ = statue
        report = _written(stage_dir)
        report["episode_evidence"][1]["settle_airborne_substeps"] = 4.0
        passed, failures = _judge(stage_dir, report)
        assert passed is False and any("disagrees with the one re-derived" in f for f in failures)
        flags = _written(stage_dir)
        flags["episode_evidence"][0]["clean"] = False
        passed, failures = _judge(stage_dir, flags)
        assert passed is False and any("per-episode clean flags differ" in f for f in failures)

    def test_rows_off_the_certification_panel_or_a_tampered_statue_are_refused(self, statue):
        stage_dir, _ = statue
        seeds = _written(stage_dir)
        seeds["episode_evidence"][2]["seed"] = 5000
        passed, failures = _judge(stage_dir, seeds)
        assert passed is False and any("not the certification panel seed 3044" in f for f in failures)
        tampered = _written(stage_dir)
        tampered["statue"]["reference"]["mean_reward"] *= 2
        passed, failures = _judge(stage_dir, tampered)
        assert passed is False and any("is not the one its own rows reduce to" in f for f in failures)
        no_statue = _written(stage_dir)
        no_statue["statue"] = None
        passed, failures = _judge(stage_dir, no_statue)
        assert passed is False and any("rolled no statue panel" in f for f in failures)

    def test_a_report_rolled_before_the_pad_cop_existed(self, statue):
        """Re-derived bit for bit under a block that does not declare it; refused under one that does, on its
        recorded thresholds and, with those restated, by name."""
        stage_dir, _ = statue
        earlier = _without_later_metrics(_written(stage_dir))
        assert "max_sole_cop_fore_aft" not in earlier["episode_evidence"][0]
        assert _judge(stage_dir, earlier) == _judge(stage_dir, _written(stage_dir)) == (True, [])
        # Under the declaring block, the thresholds it records already differ...
        passed, failures = _judge(stage_dir, earlier, max_sole_cop_fore_aft=0.8)
        assert passed is False and any("max_sole_cop_fore_aft: judged at None" in f for f in failures), failures
        # ...and with them restated, its rows still say it was never measured: a refusal naming the criterion,
        # not three episodes failed as unmeasured.
        declaring = {**CURRICULUM, "max_sole_cop_fore_aft": 0.8}
        earlier["thresholds"] = gate_config_view(declaring)["thresholds"]
        passed, failures = _judge(stage_dir, earlier, max_sole_cop_fore_aft=0.8)
        assert passed is False and len(failures) == 1
        assert "record no metric for the declared max_sole_cop_fore_aft" in failures[0]
        assert "re-roll the panel" in failures[0] and "unmeasured" not in failures[0]

    @pytest.mark.parametrize("lacking", ["every policy row", "one policy row"])
    def test_policy_rows_without_the_pad_cop_are_refused_by_name_whatever_else_carries_it(self, statue, lacking):
        """The policy's own rows decide: a statue panel that carries the metric, or the other policy rows, do
        not make a row that lacks it measured."""
        stage_dir, _ = statue
        report = _written(stage_dir)
        rows = report["episode_evidence"] if lacking == "every policy row" else report["episode_evidence"][1:2]
        for row in rows:
            del row["max_sole_cop_fore_aft"]
        assert all("max_sole_cop_fore_aft" in row for row in report["statue"]["episode_evidence"])
        report["thresholds"] = gate_config_view({**CURRICULUM, "max_sole_cop_fore_aft": 0.8})["thresholds"]
        passed, failures = _judge(stage_dir, report, max_sole_cop_fore_aft=0.8)
        assert passed is False and len(failures) == 1, failures
        assert "record no metric for the declared max_sole_cop_fore_aft" in failures[0]

    def test_a_failing_report_fails_with_its_re_derived_reasons(self, tmp_path, monkeypatch, nu):
        command = np.zeros(nu)
        command[0] = 1.0
        _record_stage(tmp_path)
        report = _report(monkeypatch, tmp_path, command)
        stance_report.write_stance_gate_report(tmp_path, report)
        passed, failures = _judge(tmp_path, _written(tmp_path))
        assert passed is False
        assert failures == [f"stage 1 {failure}" for failure in report["failures"]]


# ── publication ──────────────────────────────────────────────────────────────


class TestPublication:
    def _validate(
        self,
        stage_dir: Path,
        *,
        certified_hash: Any = None,
        normalization: Any = None,
        model_id: ModelId = MODEL_ID,
        task: Any = None,
        **curriculum: Any,
    ):
        from environments.shared.result_bundle.evidence import _validate_stance_v2_panel_evidence

        _validate_stance_v2_panel_evidence(
            stage_dir / "hold_panel_selected.csv",
            {**CURRICULUM, **curriculum},
            env_kwargs=_stage_config()["env_kwargs"],
            stage=1,
            panel_seed_start=3042,
            certified_hash=certified_hash or sha256_file(stage_dir / "models" / "robust_best_model.zip"),
            certified_normalization=normalization
            or sha256_file(stage_dir / "models" / "robust_best_model_vecnorm.pkl"),
            model_id=model_id,
            task_sha256=json.loads((stage_dir / "task_fingerprint.json").read_text())["task_sha256"]
            if task is None
            else task,
        )

    def test_the_written_panel_re_derives_the_pass(self, statue):
        stage_dir, _ = statue
        self._validate(stage_dir)

    def test_the_panel_is_bound_to_the_certified_pair_and_the_declared_gate(self, statue):
        stage_dir, _ = statue
        with pytest.raises(ResultBundleError, match="not the certified selected checkpoint"):
            self._validate(stage_dir, certified_hash="sha256:" + "0" * 64)
        with pytest.raises(ResultBundleError, match="not the certified selected statistics"):
            self._validate(stage_dir, normalization="sha256:" + "0" * 64)
        with pytest.raises(ResultBundleError, match="publication gate fails hold_quality/v2"):
            self._validate(stage_dir, min_clean_hold_lcb=0.5)

    def test_the_panel_is_bound_to_the_task_the_stage_recorded(self, statue):
        stage_dir, _ = statue
        with pytest.raises(ResultBundleError, match="not the task the stage ran"):
            self._validate(stage_dir, task="sha256:" + "0" * 64)
        with pytest.raises(ResultBundleError, match="records no task fingerprint"):
            self._validate(stage_dir, task="")

    def test_the_panel_is_bound_to_this_checkouts_measurement_definition(self, statue):
        """A registry or constant edit with MEASUREMENT_VERSION unbumped: the definition digest still moves."""
        stage_dir, _ = statue
        with pytest.raises(
            ResultBundleError, match="not this checkout's sha256:[0-9a-f]+ for tyrannosaurus_rex/anatomical"
        ):
            self._validate(stage_dir, model_id=TYRANNOSAURUS_REX)

    def test_a_tampered_row_is_refused(self, statue, tmp_path):
        stage_dir, _ = statue
        other = tmp_path / "other"
        shutil.copytree(stage_dir, other)
        path = other / "hold_panel_selected.csv"
        text = path.read_text(encoding="utf-8").replace(MEASUREMENT_VERSION, "floor-truth/v0")
        path.write_text(text, encoding="utf-8")
        with pytest.raises(ResultBundleError, match="measured under 'floor-truth/v0'"):
            self._validate(other)

    def test_a_panel_written_before_the_pad_cop_existed(self, statue, tmp_path):
        """It publishes under a block that does not declare the key, and is refused by name under one that does."""
        stage_dir, _ = statue
        # The panel measured today clears the bar: the statue's pads read under it.
        self._validate(stage_dir, max_sole_cop_fore_aft=0.8)
        other = tmp_path / "other"
        shutil.copytree(stage_dir, other)
        path = other / "hold_panel_selected.csv"
        with path.open(newline="", encoding="utf-8") as source:
            reader = csv.DictReader(source)
            columns = [column for column in reader.fieldnames or [] if column != "max_sole_cop_fore_aft"]
            rows = list(reader)
        with path.open("w", newline="", encoding="utf-8") as destination:
            writer = csv.DictWriter(destination, fieldnames=columns, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)
        self._validate(other)
        with pytest.raises(ResultBundleError, match="has no column for the declared max_sole_cop_fore_aft") as caught:
            self._validate(other, max_sole_cop_fore_aft=0.8)
        assert "re-roll the panel" in str(caught.value) and "re-derives clean" not in str(caught.value)

    @pytest.mark.parametrize(
        ("column", "message"),
        [
            ("reached_horizon", f"episode 0 claims reached_horizon=False but its length {HORIZON}"),
            ("clean", "episode 0 records clean=False but re-derives clean=True"),
            ("measurement_definition_sha256", "measured under definition sha256:0+, not this checkout's"),
        ],
    )
    def test_a_recorded_flag_or_stamp_the_rows_contradict_is_refused(self, statue, tmp_path, column, message):
        from .result_bundle_helpers import _rewrite_csv_cell

        stage_dir, _ = statue
        other = tmp_path / "other"
        shutil.copytree(stage_dir, other)
        path = other / "hold_panel_selected.csv"
        if column == "measurement_definition_sha256":
            # A panel-wide stamp: every row must carry the same value.
            with path.open(newline="", encoding="utf-8") as source:
                stamp = next(csv.DictReader(source))[column]
            path.write_text(path.read_text(encoding="utf-8").replace(stamp, "sha256:" + "0" * 64), encoding="utf-8")
        else:
            _rewrite_csv_cell(path, field=column, value="False")
        with pytest.raises(ResultBundleError, match=message):
            self._validate(other)


# ── probes and hook hygiene ──────────────────────────────────────────────────


class TestProbesAndHygiene:
    def test_a_probe_on_a_v2_stage_rolls_no_recorder_no_statue_and_writes_no_csv(self, tmp_path, monkeypatch, nu):
        panels: list[bool] = []
        original = stance_report.run_panel

        def counted(*args: Any, **kwargs: Any) -> Any:
            panels.append(bool(kwargs.get("floor_truth")))
            return original(*args, **kwargs)

        monkeypatch.setattr(stance_report, "run_panel", counted)
        report = _report(monkeypatch, tmp_path, np.zeros(nu), episodes=1, filter_actions_hz=5.0)
        assert panels == [False]  # one panel, unrecorded: no statue roll
        # Re-pinned from /v2 (decision D-D33); /v3 already named the kind-v2 report, so the bump was /v4; /v7 since
        # decision D-D82 renamed the family (R3), past every number the family used.
        assert report["schema"] == "mesozoic.hold-gate-report/v7"
        assert report["scored_gate_kind"] == "hold_quality/v1" and report["gate_kind"] == STANCE_GATE_V2_KIND
        assert "statue" not in report and "measurement" not in report
        written = stance_report.write_stance_gate_report(tmp_path, report)
        assert set(written) == {"stance_gate_report_txt", "stance_gate_report_json"}
        assert not (tmp_path / "hold_panel_selected.csv").exists()
        text = written["stance_gate_report_txt"].read_text(encoding="utf-8")
        assert "PROBE" in text and "scored the 'hold_quality/v1' criteria" in text
        passed, failures = _judge(tmp_path, report)
        assert passed is False

    def test_the_recorder_is_detached_and_the_env_closed_when_the_rollout_raises(self, tmp_path, monkeypatch, nu):
        from environments.shared.gait.recorder import SubstepContactRecorder

        detached: list[bool] = []
        original_detach = SubstepContactRecorder.detach

        def detach(self: SubstepContactRecorder) -> None:
            original_detach(self)
            detached.append(self.attached)

        monkeypatch.setattr(SubstepContactRecorder, "detach", detach)
        model, vecnorm = _handoff(tmp_path)
        monkeypatch.setattr(
            stance_report, "_load_policy", lambda *a, **k: (_scripted(np.zeros(nu), raise_at=20), "scripted")
        )
        with pytest.raises(RuntimeError, match="failed mid-episode"):
            stance_report.build_stance_gate_report(
                MODEL_ID, 1, stage_config=_stage_config(), model_path=str(model), vecnorm_path=str(vecnorm)
            )
        assert detached == [False]

    def test_a_block_the_gate_cannot_judge_is_refused_before_anything_is_rolled(self, monkeypatch):
        monkeypatch.setattr(stance_report, "run_panel", lambda *a, **k: pytest.fail("rolled a panel"))
        incomplete = _stage_config()
        del incomplete["curriculum_kwargs"]["min_all_feet_support"]
        with pytest.raises(ValueError, match="min_all_feet_support is missing"):
            stance_report.build_stance_gate_report(MODEL_ID, 1, stage_config=incomplete, zero_action=True)
        with pytest.raises(ValueError, match="spawn grace"):
            stance_report.build_stance_gate_report(
                MODEL_ID, 1, stage_config=_stage_config(settle_steps=5), zero_action=True
            )

    def test_a_zero_action_report_is_its_own_statue_and_certifies_no_checkpoint(self, tmp_path):
        report = stance_report.build_stance_gate_report(MODEL_ID, 1, stage_config=_stage_config(), zero_action=True)
        assert report["passed"] is True
        assert report["statue"]["reused_policy_panel"] is True
        assert report["handoff"] == {"checkpoint": None, "checkpoint_sha256": None, "normalization_sha256": None}
        _handoff(tmp_path)
        _record_stage(tmp_path)
        passed, failures = _judge(tmp_path, report)
        assert passed is False and any("scored checkpoint None" in failure for failure in failures)
