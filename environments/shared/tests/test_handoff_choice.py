"""The hold and recover handoffs chosen by the gated statistic (decision D-D80).

``reporting.handoff_choice`` rolls each candidate checkpoint (``robust_best_model``,
``best_model``, the final pair) on a selection panel disjoint from the
certification panel and records the winner in ``models/handoff_choice.json``;
the judges then refuse a hold certificate or a recover panel whose handoff
is not that recorded, current choice.  Here the rollouts are stubbed (the real
grid is rolled in ``test_stance_heading_report.py`` and end to end in
``test_handoff_choice_training.py``), so the ranking, the record, the
re-choice rule and every refusal are exercised directly.
"""

from __future__ import annotations

import copy
import json
import logging
import math
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from environments.shared.config import load_stage_config
from environments.shared.constants import HANDOFF_SELECTION_SEED_START, PUBLICATION_SEED_START
from environments.shared.curriculum import recovery_gate, stance_heading_gate
from environments.shared.curriculum.checkpoints import recorded_handoff_choice, select_handoff_checkpoint
from environments.shared.curriculum.gate_resolver import (
    GateResolutionError,
    evaluate_recovery_gate_from_resolution,
    evaluate_recovery_selection,
)
from environments.shared.curriculum.gate_schema import gate_config_sha256, gate_config_view
from environments.shared.curriculum.recovery_gate import RECOVERY_GATE_KIND, RecoveryGateResult
from environments.shared.curriculum.stance_heading_gate import HEADING_GRID_DEG, STANCE_HEADING_GATE_KIND
from environments.shared.harnesses import freeze_recovery_gate as fz
from environments.shared.model_id import ModelId
from environments.shared.recovery_evaluation import EpisodeRecord, RecoveryPanelEvidence
from environments.shared.reporting import evaluate_stage_gate, handoff_choice, stage_artifacts, stance_report
from environments.shared.reporting.gates import stance_heading_report_refusals

from .handoff_choice_helpers import handoff_pair, record_choice
from .recovery_panel_helpers import recovery_panel, synthetic_judge
from .stance_heading_helpers import HEADING_CURRICULUM, heading_choice, heading_report
from .test_recovery_gate_wiring import (
    POLICY_PANEL,
    RECOVERY_CURRICULUM,
    STATUE_PANEL,
    TASK_SHA256,
    _stage_dir,
    _successes_by_seed,
)

TYRANNOSAURUS_REX = ModelId("tyrannosaurus_rex", "anatomical")


def _pair(models: Path, name: str, content: str) -> None:
    models.mkdir(parents=True, exist_ok=True)
    (models / f"{name}.zip").write_bytes(f"{content} weights".encode())
    (models / f"{name}_vecnorm.pkl").write_bytes(f"{content} statistics".encode())


def _models(tmp_path: Path) -> Path:
    """``robust_best_model`` and ``best_model`` one pair (the same bytes), and a different final pair."""
    models = tmp_path / "01_hold" / "models"
    _pair(models, "robust_best_model", "early")
    _pair(models, "best_model", "early")
    _pair(models, "stage1_final", "late")
    return models


def _stance_config(**curriculum: Any) -> dict[str, Any]:
    config = copy.deepcopy(load_stage_config(TYRANNOSAURUS_REX, 1))
    config["curriculum_kwargs"] = {**HEADING_CURRICULUM, **curriculum}
    return config


def _heading_verdict(passed: bool, n_clean: int, *, n: int = 40, headings_passed: int = 6) -> Any:
    """A stand-in for ``StanceHeadingResult``: the fields the key and the record read."""
    lcb = recovery_gate.binomial_lcb(n_clean, n)
    per_heading = tuple(
        (yaw, SimpleNamespace(passed=index < headings_passed, clean_lcb=lcb))
        for index, yaw in enumerate(HEADING_GRID_DEG)
    )
    return SimpleNamespace(
        passed=passed,
        failures=() if passed else (f"seeds clean at every heading {n_clean}/{n}",),
        n_seeds=n,
        n_clean_seeds=n_clean,
        clean_seed_lcb=lcb,
        per_heading=per_heading,
    )


class _GridStub:
    """``stance_report.roll_stance_heading_grid`` replaced: a verdict per checkpoint, every call recorded."""

    def __init__(self, verdicts: dict[str, Any]) -> None:
        self.verdicts = verdicts
        self.calls: list[dict[str, Any]] = []

    def __call__(self, model_id: Any, stage: Any, **kwargs: Any) -> tuple[dict[str, Any], Any]:
        self.calls.append(kwargs)
        verdict = self.verdicts[Path(kwargs["model_path"]).name]
        if isinstance(verdict, Exception):
            raise verdict
        seeds = [kwargs["seed"] + index for index in range(kwargs["episodes"])]
        return {"seeds": seeds}, verdict


# ── the hold selection key ───────────────────────────────────────────────────


def test_the_stance_key_ranks_a_pass_first_then_the_certifying_bound_then_the_headings():
    key = stance_heading_gate.handoff_selection_key
    assert key(_heading_verdict(True, 37)) > key(_heading_verdict(False, 40, headings_passed=5))
    assert key(_heading_verdict(True, 40)) > key(_heading_verdict(True, 38))
    assert key(_heading_verdict(False, 36, headings_passed=6)) > key(_heading_verdict(False, 36, headings_passed=4))
    refused = SimpleNamespace(passed=False, clean_seed_lcb=math.nan, per_heading=())
    assert key(refused) == (0.0, -math.inf, 0.0, -math.inf) < key(_heading_verdict(False, 0))
    assert "ties keep the candidate order" in stance_heading_gate.HANDOFF_SELECTION_RULE


def test_the_recovery_key_ranks_a_pass_first_then_the_success_bound_then_the_paired_bound():
    key = handoff_choice.recovery_selection_key

    def result(passed: bool, lcb: float, paired: float | None) -> RecoveryGateResult:
        return RecoveryGateResult(
            passed=passed, failures=(), success_fraction=0.5, success_lcb=lcb, paired_delta_lcb=paired
        )

    assert key(result(True, 0.31, 0.21)) > key(result(False, 0.9, 0.9))
    assert key(result(True, 0.4, 0.2)) > key(result(True, 0.35, 0.5))
    assert key(result(True, 0.4, 0.3)) > key(result(True, 0.4, 0.25))
    assert key(result(False, math.nan, None)) == (0.0, -math.inf, -math.inf)


# ── the hold chooser ─────────────────────────────────────────────────────────


def test_the_stance_choice_ranks_each_distinct_pair_once_on_its_selection_grid(tmp_path, monkeypatch):
    models = _models(tmp_path)
    stub = _GridStub(
        {"robust_best_model.zip": _heading_verdict(False, 33), "stage1_final.zip": _heading_verdict(True, 39)}
    )
    monkeypatch.setattr(stance_report, "roll_stance_heading_grid", stub)
    config = _stance_config()
    record = handoff_choice.choose_stance_heading_handoff(
        TYRANNOSAURUS_REX, 1, stage_config=config, model_dir=models, final_stem=models / "stage1_final"
    )
    assert record is not None and record["selected"] == "stage1_final"
    # best_model is robust_best_model's pair: rolled once, recorded under both names.
    assert [Path(call["model_path"]).name for call in stub.calls] == ["robust_best_model.zip", "stage1_final.zip"]
    by_name = {entry["name"]: entry for entry in record["candidates"]}
    assert by_name["best_model"]["same_pair_as"] == "robust_best_model"
    assert by_name["best_model"]["key"] == by_name["robust_best_model"]["key"]
    assert by_name["stage1_final"]["n_clean_seeds"] == 39 and by_name["robust_best_model"]["passed"] is False
    # One statue grid for every candidate, on the selection seeds, at the certificate's size.
    assert stub.calls[0]["statue_cache"] is stub.calls[1]["statue_cache"]
    assert {call["seed"] for call in stub.calls} == {HANDOFF_SELECTION_SEED_START}
    assert {call["episodes"] for call in stub.calls} == {40}
    assert record["plan"]["seeds"] == [HANDOFF_SELECTION_SEED_START + index for index in range(40)]
    assert record["plan"]["heading_grid_deg"] == list(HEADING_GRID_DEG)
    assert not set(record["plan"]["seeds"]) & set(range(PUBLICATION_SEED_START, PUBLICATION_SEED_START + 40))
    assert record["gate_kind"] == STANCE_HEADING_GATE_KIND
    assert record["gate_sha256"] == gate_config_sha256(gate_config_view(config["curriculum_kwargs"]))
    assert record["rule"] == stance_heading_gate.HANDOFF_SELECTION_RULE
    # Every reader of the handoff follows it.
    assert select_handoff_checkpoint(models)[0] == "stage1_final"
    assert recorded_handoff_choice(models)[1] is None
    assert json.loads((models / "handoff_choice.json").read_text())["selected"] == "stage1_final"


def test_a_single_distinct_pair_is_chosen_without_a_selection_grid(tmp_path, monkeypatch):
    """A stage that evaluated nothing has its final pair alone: that pair is the choice, and nothing is rolled."""
    models = tmp_path / "01_hold" / "models"
    _pair(models, "stage1_final", "late")
    stub = _GridStub({})
    monkeypatch.setattr(stance_report, "roll_stance_heading_grid", stub)
    record = handoff_choice.choose_stance_heading_handoff(
        TYRANNOSAURUS_REX, 1, stage_config=_stance_config(), model_dir=models, final_stem=models / "stage1_final"
    )
    assert stub.calls == [] and record is not None and record["selected"] == "stage1_final"
    (entry,) = record["candidates"]
    assert entry["note"] == handoff_choice.ONLY_PAIR_NOTE and entry["key"] is None
    assert record["plan"]["seeds"][0] == HANDOFF_SELECTION_SEED_START
    assert select_handoff_checkpoint(models)[0] == "stage1_final"


def test_a_stance_tie_hands_on_what_the_reward_rule_did(tmp_path, monkeypatch):
    models = _models(tmp_path)
    stub = _GridStub({name: _heading_verdict(True, 40) for name in ("robust_best_model.zip", "stage1_final.zip")})
    monkeypatch.setattr(stance_report, "roll_stance_heading_grid", stub)
    record = handoff_choice.choose_stance_heading_handoff(
        TYRANNOSAURUS_REX, 1, stage_config=_stance_config(), model_dir=models, final_stem=models / "stage1_final"
    )
    assert record is not None and record["selected"] == "robust_best_model"


def test_a_stance_candidate_that_cannot_be_rolled_ranks_last_and_none_rolled_writes_nothing(tmp_path, monkeypatch):
    models = _models(tmp_path)
    stub = _GridStub(
        {"robust_best_model.zip": _heading_verdict(False, 0), "stage1_final.zip": RuntimeError("the grid raised")}
    )
    monkeypatch.setattr(stance_report, "roll_stance_heading_grid", stub)
    record = handoff_choice.choose_stance_heading_handoff(
        TYRANNOSAURUS_REX, 1, stage_config=_stance_config(), model_dir=models, final_stem=models / "stage1_final"
    )
    assert record is not None and record["selected"] == "robust_best_model"
    final = next(entry for entry in record["candidates"] if entry["name"] == "stage1_final")
    assert final["key"] is None and "the grid raised" in final["error"]
    (models / "handoff_choice.json").unlink()
    stub.verdicts["robust_best_model.zip"] = RuntimeError("this one too")
    with pytest.raises(handoff_choice.HandoffChoiceError, match="no candidate's selection panel could be rolled"):
        handoff_choice.choose_stance_heading_handoff(
            TYRANNOSAURUS_REX, 1, stage_config=_stance_config(), model_dir=models, final_stem=models / "stage1_final"
        )
    assert not (models / "handoff_choice.json").exists()


def test_a_stance_choice_on_the_certification_seeds_or_of_another_kind_is_refused_before_rolling(tmp_path, monkeypatch):
    models = _models(tmp_path)
    stub = _GridStub({})
    monkeypatch.setattr(stance_report, "roll_stance_heading_grid", stub)
    with pytest.raises(handoff_choice.HandoffChoiceError, match="shares 39 seed"):
        handoff_choice.choose_stance_heading_handoff(
            TYRANNOSAURUS_REX, 1, stage_config=_stance_config(), model_dir=models, seed_start=PUBLICATION_SEED_START + 1
        )
    with pytest.raises(handoff_choice.HandoffChoiceError, match="not 'hold_quality_heading/v1'"):
        handoff_choice.choose_stance_heading_handoff(
            TYRANNOSAURUS_REX, 1, stage_config=_stance_config(gate_kind="hold_quality/v2"), model_dir=models
        )
    assert stub.calls == [] and not (models / "handoff_choice.json").exists()
    assert (
        handoff_choice.choose_stance_heading_handoff(
            TYRANNOSAURUS_REX, 1, stage_config=_stance_config(), model_dir=tmp_path / "empty" / "models"
        )
        is None
    )


def test_the_stance_grid_shares_its_statue_only_within_one_context():
    """A statue cache filled for one grid refuses another's (the cache's context check, without a rollout)."""
    cache: dict[Any, Any] = {"context": ("another grid",)}
    with pytest.raises(ValueError, match="statue cache was filled for another"):
        stance_report.roll_stance_heading_grid(
            TYRANNOSAURUS_REX,
            1,
            stage_config=_stance_config(),
            zero_action=True,
            episodes=1,
            seed=HANDOFF_SELECTION_SEED_START,
            statue_cache=cache,
        )


# ── the recover chooser ──────────────────────────────────────────────────────


def _recovery_config() -> dict[str, Any]:
    config = copy.deepcopy(load_stage_config(TYRANNOSAURUS_REX, "recover"))
    config["curriculum_kwargs"] = dict(RECOVERY_CURRICULUM)
    return config


def _selection_seeds(start: int = HANDOFF_SELECTION_SEED_START) -> list[int]:
    return [start + index for index in range(len(POLICY_PANEL))]


@pytest.fixture(autouse=True)
def _synthetic_judge(monkeypatch):
    monkeypatch.setattr(
        "environments.shared.recovery_calibration.load_recovery_calibration", lambda model_id: synthetic_judge()
    )


def _selection(resolution: dict[str, Any], policies: dict[str, Any]) -> fz.RecoverySelection:
    seeds = _selection_seeds()
    return fz.RecoverySelection(
        resolution=resolution,
        resolution_sha256=resolution["resolution_sha256"],
        seeds=tuple(seeds),
        certification_seeds=tuple(range(PUBLICATION_SEED_START, PUBLICATION_SEED_START + len(seeds))),
        required_nulls=("zero_action", "brace"),
        nulls={name: dict(zip(seeds, STATUE_PANEL)) for name in ("zero_action", "brace")},
        policies=policies,
    )


def test_the_recovery_choice_judges_each_pair_against_the_nulls_rolled_on_its_seeds(tmp_path, monkeypatch):
    stage_dir = _stage_dir(tmp_path, chosen=False)
    resolution = json.loads((stage_dir / "gate_resolution.json").read_text())
    models = stage_dir / "models"
    _pair(models, "robust_best_model", "early")
    _pair(models, "best_model", "early")
    _pair(models, "recover_final", "late")
    seeds = _selection_seeds()
    rolled: list[Any] = []

    def roll(stage_dir_arg: Any, pairs: Any, **kwargs: Any) -> fz.RecoverySelection:
        rolled.append((Path(stage_dir_arg), [name for name, _, _ in pairs], kwargs))
        return _selection(
            resolution,
            {
                "robust_best_model": dict(zip(seeds, POLICY_PANEL)),  # 20/40: passes the frozen bars
                "recover_final": dict(zip(seeds, (True,) * 26 + (False,) * 14)),
            },
        )

    monkeypatch.setattr(fz, "roll_recovery_selection", roll)
    record = handoff_choice.choose_recovery_handoff(
        TYRANNOSAURUS_REX,
        "recover",
        stage_config=_recovery_config(),
        model_dir=models,
        final_stem=models / "recover_final",
    )
    assert rolled == [
        (
            stage_dir,
            ["robust_best_model", "recover_final"],
            {
                "model_id": TYRANNOSAURUS_REX,
                "stage": "recover",
                "seed_start": HANDOFF_SELECTION_SEED_START,
                "algorithm": "ppo",
            },
        )
    ]
    assert record is not None and record["selected"] == "recover_final"
    assert record["resolution_sha256"] == resolution["resolution_sha256"]
    assert record["plan"]["seeds"] == seeds and record["plan"]["null_successes"] == {"zero_action": 0, "brace": 0}
    by_name = {entry["name"]: entry for entry in record["candidates"]}
    assert by_name["robust_best_model"]["passed"] is by_name["recover_final"]["passed"] is True
    assert (
        by_name["recover_final"]["n_successes"] == 26 and by_name["best_model"]["same_pair_as"] == "robust_best_model"
    )
    assert record["rule"] == handoff_choice.RECOVERY_SELECTION_RULE and record["algorithm"] == "ppo"
    assert select_handoff_checkpoint(models)[0] == "recover_final"
    # A SAC stage loads its candidates as SAC, as its certification panel loads the handoff.
    (models / "handoff_choice.json").unlink()
    rolled.clear()
    sac = handoff_choice.choose_recovery_handoff(
        TYRANNOSAURUS_REX,
        "recover",
        stage_config=_recovery_config(),
        model_dir=models,
        final_stem=models / "recover_final",
        algorithm="sac",
    )
    assert rolled[0][2]["algorithm"] == "sac" and sac is not None and sac["algorithm"] == "sac"


def test_ensure_handoff_choice_passes_the_stages_algorithm(tmp_path, monkeypatch):
    stage_dir = _stage_dir(tmp_path, chosen=False)
    handoff_pair(stage_dir)
    seen: list[Any] = []
    monkeypatch.setattr(handoff_choice, "choose_handoff", lambda *a, **k: seen.append(k.get("algorithm")))
    stage_artifacts.ensure_handoff_choice(
        model_id=TYRANNOSAURUS_REX,
        stage="recover",
        stage_config=_recovery_config(),
        model_dir=stage_dir / "models",
        algorithm="sac",
    )
    assert seen == ["sac"]


def test_two_saves_of_one_policy_are_one_pair_whatever_their_save_times(tmp_path, monkeypatch):
    """SB3 stamps each archive member with its save time: identical members are one pair, rolled once."""
    import zipfile

    models = tmp_path / "01_hold" / "models"
    models.mkdir(parents=True)
    for name, stamp in (("robust_best_model", (2026, 11, 28, 20, 0, 0)), ("best_model", (2026, 11, 28, 20, 0, 4))):
        with zipfile.ZipFile(models / f"{name}.zip", "w") as archive:
            for member in ("data", "policy.pth"):
                archive.writestr(zipfile.ZipInfo(member, date_time=stamp), f"the same {member}")
        (models / f"{name}_vecnorm.pkl").write_bytes(b"the same statistics")
    _pair(models, "stage1_final", "late")
    assert (models / "robust_best_model.zip").read_bytes() != (models / "best_model.zip").read_bytes()
    stub = _GridStub(
        {"robust_best_model.zip": _heading_verdict(True, 40), "stage1_final.zip": _heading_verdict(True, 39)}
    )
    monkeypatch.setattr(stance_report, "roll_stance_heading_grid", stub)
    record = handoff_choice.choose_stance_heading_handoff(
        TYRANNOSAURUS_REX, 1, stage_config=_stance_config(), model_dir=models, final_stem=models / "stage1_final"
    )
    assert [Path(call["model_path"]).name for call in stub.calls] == ["robust_best_model.zip", "stage1_final.zip"]
    assert record is not None
    best = next(entry for entry in record["candidates"] if entry["name"] == "best_model")
    robust = next(entry for entry in record["candidates"] if entry["name"] == "robust_best_model")
    assert best["same_pair_as"] == "robust_best_model" and best["checkpoint_sha256"] != robust["checkpoint_sha256"]


def test_widening_requires_a_current_choice_on_every_choosing_kind(tmp_path):
    """A hold parent with no record (certified before D-D80) is refused, as its judge refuses it; a current record
    is followed; a record that no longer ranks the stage's pairs refuses; a locomote stage's choice is required as
    before."""
    from environments.shared.scripts.widen_checkpoint import WidenError, _refuse_unchosen_command_handoff

    stance = {"curriculum": dict(HEADING_CURRICULUM)}
    handoff_pair(tmp_path)
    with pytest.raises(WidenError, match="hold_quality_heading/v1 stage.*there is none"):
        _refuse_unchosen_command_handoff(tmp_path, stance)
    heading_choice(tmp_path)
    _refuse_unchosen_command_handoff(tmp_path, stance)  # a valid, current record
    _pair(tmp_path / "models", "stage1_final", "late")
    with pytest.raises(WidenError, match="hold_quality_heading/v1 stage.*no longer|cannot be honored"):
        _refuse_unchosen_command_handoff(tmp_path, stance)
    walk = tmp_path / "locomote"
    handoff_pair(walk)
    with pytest.raises(WidenError, match="there is none"):
        _refuse_unchosen_command_handoff(walk, {"curriculum": {"gate_kind": "command_tracking/v1"}})


def test_the_selection_verdict_is_the_frozen_gate_verdict_on_the_same_outcomes(tmp_path):
    """The same outcomes paired against the same null give the frozen path's verdict, whatever the seed block."""
    stage_dir = _stage_dir(tmp_path, chosen=False)
    resolution = json.loads((stage_dir / "gate_resolution.json").read_text())
    seeds = _selection_seeds()
    selected = evaluate_recovery_selection(
        resolution,
        dict(zip(seeds, POLICY_PANEL)),
        {name: dict(zip(seeds, STATUE_PANEL)) for name in ("zero_action", "brace")},
    )
    frozen = evaluate_recovery_gate_from_resolution(
        stage_dir, current_task_sha256=TASK_SHA256, policy_successes_by_seed=_successes_by_seed()
    )
    assert selected == frozen
    with pytest.raises(GateResolutionError, match="was not rolled"):
        evaluate_recovery_selection(resolution, dict(zip(seeds, POLICY_PANEL)), {})
    with pytest.raises(GateResolutionError, match="do not pair"):
        evaluate_recovery_selection(
            resolution, dict(zip(seeds, POLICY_PANEL)), {"zero_action": _successes_by_seed(STATUE_PANEL)}
        )


class _FakeEnv:
    action_space = SimpleNamespace(shape=(3,))

    def close(self) -> None:
        pass


def _wire_selection(monkeypatch: Any) -> list[dict[str, Any]]:
    monkeypatch.setattr(fz, "stage_task_fingerprint", lambda model_id, stage: {"task_sha256": TASK_SHA256})
    monkeypatch.setattr(fz, "build_env", lambda model_id, stage: _FakeEnv())
    monkeypatch.setattr(fz, "policy_controller", lambda *a, **k: lambda obs: obs)
    rolled: list[dict[str, Any]] = []

    def fake_roll(env: Any, predict: Any, **kwargs: Any) -> RecoveryPanelEvidence:
        rolled.append(kwargs)
        episodes = tuple(
            EpisodeRecord(
                controller_id=kwargs["controller_id"],
                episode=index + 1,
                panel_seed=kwargs["seed"] + index,
                length=1000,
                full_horizon=True,
                n_pushes=4,
                n_recovered=4,
                success=index % 2 == 0,
                reward=1.0,
            )
            for index in range(kwargs["episodes"])
        )
        return RecoveryPanelEvidence(kwargs["controller_id"], episodes, (), kwargs["safe_set"])

    monkeypatch.setattr(fz, "roll_recovery_panel", fake_roll)
    return rolled


def test_the_recovery_selection_rolls_the_nulls_and_each_pair_on_the_selection_seeds(tmp_path, monkeypatch):
    stage_dir = _stage_dir(tmp_path, chosen=False)
    rolled = _wire_selection(monkeypatch)
    selection = fz.roll_recovery_selection(
        stage_dir,
        [("robust_best_model", "a.zip", "a.pkl")],
        model_id=TYRANNOSAURUS_REX,
        seed_start=HANDOFF_SELECTION_SEED_START,
    )
    assert [call["controller_id"] for call in rolled] == [
        "selection_zero_action",
        "selection_brace",
        "selection_robust_best_model",
    ]
    assert {call["seed"] for call in rolled} == {HANDOFF_SELECTION_SEED_START}
    assert {call["episodes"] for call in rolled} == {len(POLICY_PANEL)}
    # The frozen judge: the spec's window, as the certification panel rolls it.
    assert {(call["t_recover_steps"], call["dwell_steps"]) for call in rolled} == {(100, 50)}
    assert list(selection.seeds) == _selection_seeds() and selection.required_nulls == ("zero_action", "brace")
    assert sorted(selection.policies["robust_best_model"]) == _selection_seeds()
    assert not set(selection.seeds) & set(selection.certification_seeds)
    with pytest.raises(GateResolutionError, match="shares 39 seed"):
        fz.roll_recovery_selection(stage_dir, [], model_id=TYRANNOSAURUS_REX, seed_start=PUBLICATION_SEED_START + 1)


def test_a_required_brace_without_its_recorded_action_is_refused(tmp_path, monkeypatch):
    """A resolution whose brace null was frozen without its held action cannot roll the brace on other seeds."""
    from environments.shared.curriculum.gate_resolver import build_gate_resolution, write_gate_resolution

    from .test_recovery_gate_wiring import FROZEN_THRESHOLDS, _null_evidence

    stage_dir = _stage_dir(tmp_path, resolution=False)
    zero = _null_evidence()
    brace = recovery_panel(STATUE_PANEL, controller_id="brace")
    resolution = build_gate_resolution(
        task_fingerprint={"task_sha256": TASK_SHA256, "species": "tyrannosaurus_rex", "embodiment": "anatomical"},
        thresholds=FROZEN_THRESHOLDS,
        null_evidence={"zero_action": zero, "brace": brace},
        panel_seed_start=PUBLICATION_SEED_START,
        evaluation_spec=synthetic_judge().evaluation_spec(),
    )
    write_gate_resolution(stage_dir, resolution)
    _wire_selection(monkeypatch)
    with pytest.raises(GateResolutionError, match="no brace held_action"):
        fz.roll_recovery_selection(
            stage_dir,
            [("robust_best_model", "a.zip", "a.pkl"), ("recover_final", "b.zip", "b.pkl")],
            model_id=TYRANNOSAURUS_REX,
            seed_start=HANDOFF_SELECTION_SEED_START,
        )


# ── the judges ───────────────────────────────────────────────────────────────


def _stance_judge(report: Any, stage_dir: Path) -> tuple[bool, list[str]]:
    return evaluate_stage_gate(
        dict(HEADING_CURRICULUM), {"best_model_reward": 1e9}, stage=1, stance_report=report, stage_dir=stage_dir
    )


def test_the_stance_judge_refuses_a_certificate_of_an_unchosen_handoff(tmp_path):
    report = heading_report(tmp_path, choose=False)
    passed, failures = _stance_judge(report, tmp_path)
    assert passed is False and any("no valid handoff choice" in failure for failure in failures), failures
    assert any("choose_stance_heading_handoff" in failure for failure in failures)
    heading_choice(tmp_path)
    assert _stance_judge(report, tmp_path) == (True, [])


def test_the_stance_judge_refuses_a_choice_on_the_certification_seeds_another_gate_or_a_stale_one(tmp_path):
    report = heading_report(tmp_path, choose=False)
    heading_choice(tmp_path, seed_start=PUBLICATION_SEED_START + 1)
    refusals = stance_heading_report_refusals(HEADING_CURRICULUM, report, stage=1, stage_dir=tmp_path)
    assert any("sharing 39 seed(s)" in refusal for refusal in refusals), refusals
    heading_choice(tmp_path, {**HEADING_CURRICULUM, "min_clean_hold_lcb": 0.7})
    refusals = stance_heading_report_refusals(HEADING_CURRICULUM, report, stage=1, stage_dir=tmp_path)
    assert any("was chosen under gate" in refusal for refusal in refusals), refusals
    heading_choice(tmp_path, task_sha256="sha256:" + "0" * 64)
    refusals = stance_heading_report_refusals(HEADING_CURRICULUM, report, stage=1, stage_dir=tmp_path)
    assert any("was chosen on task" in refusal for refusal in refusals), refusals
    heading_choice(tmp_path)
    _pair(tmp_path / "models", "stage1_final", "late")  # a pair the choice did not rank
    refusals = stance_heading_report_refusals(HEADING_CURRICULUM, report, stage=1, stage_dir=tmp_path)
    assert any("no longer a choice among the stage's checkpoints" in refusal for refusal in refusals), refusals


def test_the_stance_judge_still_reports_the_certificates_own_refusals_beside_a_missing_choice(tmp_path):
    report = heading_report(tmp_path, choose=False)
    report["headings"][0]["episode_evidence"][0]["length"] = "seventy"
    passed, failures = _stance_judge(report, tmp_path)
    assert passed is False
    assert any("no valid handoff choice" in failure for failure in failures)
    assert len(failures) > 1, failures


def test_a_choice_naming_another_pair_moves_the_handoff_and_the_certificate_of_the_old_one_is_refused(tmp_path):
    report = heading_report(tmp_path)  # scored robust_best_model
    handoff_pair(tmp_path, name="best_model")
    heading_choice(tmp_path, handoff_name="best_model")
    assert select_handoff_checkpoint(tmp_path / "models")[0] == "best_model"
    refusals = stance_heading_report_refusals(HEADING_CURRICULUM, report, stage=1, stage_dir=tmp_path)
    assert any("not the handoff best_model" in refusal for refusal in refusals), refusals


def _recovery_judge(stage_dir: Path, curriculum: dict[str, Any] | None = None) -> tuple[bool, list[str]]:
    return evaluate_stage_gate(
        dict(RECOVERY_CURRICULUM if curriculum is None else curriculum),
        {},
        stage="recover",
        stage_dir=stage_dir,
        recovery_successes_by_seed=_successes_by_seed(),
    )


def test_the_recovery_judge_refuses_an_unchosen_handoff_and_one_with_no_pair(tmp_path):
    stage_dir = _stage_dir(tmp_path, chosen=False)
    passed, failures = _recovery_judge(stage_dir)
    assert passed is False and any("no complete handoff pair" in failure for failure in failures), failures
    handoff_pair(stage_dir)
    passed, failures = _recovery_judge(stage_dir)
    assert passed is False and any("no valid handoff choice" in failure for failure in failures), failures
    assert any("choose_recovery_handoff" in failure for failure in failures)


def test_the_recovery_judge_refuses_a_choice_under_another_resolution_or_on_the_panel_seeds(tmp_path):
    stage_dir = _stage_dir(tmp_path)
    assert _recovery_judge(stage_dir) == (True, [])

    def choose(**kwargs: Any) -> None:
        record_choice(
            stage_dir,
            RECOVERY_CURRICULUM,
            model_id=TYRANNOSAURUS_REX,
            stage="recover",
            task_sha256=TASK_SHA256,
            episodes=len(POLICY_PANEL),
            **kwargs,
        )

    choose(extra={"resolution_sha256": "sha256:" + "f" * 64})
    passed, failures = _recovery_judge(stage_dir)
    assert passed is False and any("frozen gate resolution" in failure for failure in failures), failures
    resolution = json.loads((stage_dir / "gate_resolution.json").read_text())
    choose(extra={"resolution_sha256": resolution["resolution_sha256"]}, seed_start=PUBLICATION_SEED_START)
    passed, failures = _recovery_judge(stage_dir)
    assert passed is False and any("sharing 40 seed(s)" in failure for failure in failures), failures


# ── whether a recorded choice stands, and the hook that makes it ─────────────


def test_a_recorded_stance_choice_stands_until_its_gate_task_pairs_or_grid_change(tmp_path, monkeypatch):
    models = tmp_path / "models"
    _pair(models, "robust_best_model", "early")
    config = _stance_config()
    from environments.shared.task_fingerprint import stage_task_fingerprint

    task = stage_task_fingerprint(TYRANNOSAURUS_REX, 1, env_kwargs=dict(config["env_kwargs"]))["task_sha256"]

    def problem(stage_config: dict[str, Any] = config) -> Any:
        return handoff_choice.recorded_choice_problem(
            model_id=TYRANNOSAURUS_REX, stage=1, stage_config=stage_config, model_dir=models
        )

    assert problem() == "handoff_choice.json is absent"
    heading_choice(tmp_path, config["curriculum_kwargs"], task_sha256=task)
    assert problem() is None
    assert problem(_stance_config(min_clean_hold_lcb=0.7)) == "it was made under another gate"
    assert problem(_stance_config(hold_report_episodes=20)) == (
        "its selection grid is not the one the stage's certificate size plans now"
    )
    heading_choice(tmp_path, config["curriculum_kwargs"], task_sha256="sha256:" + "0" * 64)
    assert problem() == "it was made on another task"
    heading_choice(tmp_path, config["curriculum_kwargs"], task_sha256=task)
    record = json.loads((models / "handoff_choice.json").read_text())
    record["candidates"][0]["error"] = "OSError: [Errno 5] Input/output error"
    (models / "handoff_choice.json").write_text(json.dumps(record))
    assert problem() == "its selection panel of robust_best_model could not be rolled"
    heading_choice(tmp_path, config["curriculum_kwargs"], task_sha256=task)
    _pair(models, "stage1_final", "late")
    assert "stage1_final" in str(problem())


def test_ensure_handoff_choice_chooses_only_when_the_recorded_choice_does_not_stand(tmp_path, monkeypatch, caplog):
    models = tmp_path / "models"
    _pair(models, "robust_best_model", "early")
    config = _stance_config()
    calls: list[Any] = []

    def choose(model_id: Any, stage: Any, **kwargs: Any) -> dict[str, Any]:
        calls.append(kwargs)
        from environments.shared.task_fingerprint import stage_task_fingerprint

        task = stage_task_fingerprint(model_id, stage, env_kwargs=dict(kwargs["stage_config"]["env_kwargs"]))
        return heading_choice(
            tmp_path, dict(kwargs["stage_config"]["curriculum_kwargs"]), task_sha256=task["task_sha256"]
        )

    monkeypatch.setattr(handoff_choice, "choose_handoff", choose)
    ensure = stage_artifacts.ensure_handoff_choice
    assert ensure(model_id=TYRANNOSAURUS_REX, stage=1, stage_config=config, model_dir=models) is not None
    assert ensure(model_id=TYRANNOSAURUS_REX, stage=1, stage_config=config, model_dir=models) is None
    assert len(calls) == 1
    edited = _stance_config(min_clean_hold_lcb=0.7)
    assert ensure(model_id=TYRANNOSAURUS_REX, stage=1, stage_config=edited, model_dir=models) is not None
    assert len(calls) == 2

    def broken(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("the grid raised")

    monkeypatch.setattr(handoff_choice, "choose_handoff", broken)
    with caplog.at_level(logging.WARNING):
        assert ensure(model_id=TYRANNOSAURUS_REX, stage=1, stage_config=config, model_dir=models) is None
    assert "could not be chosen by the gated statistic" in caplog.text
    # Other kinds are left alone.
    reward = _stance_config(gate_kind="reward_and_length/v1")
    assert ensure(model_id=TYRANNOSAURUS_REX, stage=1, stage_config=reward, model_dir=models) is None


def test_a_recovery_stage_with_no_frozen_resolution_is_not_chosen(tmp_path, monkeypatch):
    stage_dir = _stage_dir(tmp_path, resolution=False)
    handoff_pair(stage_dir)
    monkeypatch.setattr(handoff_choice, "choose_handoff", lambda *a, **k: pytest.fail("chosen without a resolution"))
    assert (
        stage_artifacts.ensure_handoff_choice(
            model_id=TYRANNOSAURUS_REX,
            stage="recover",
            stage_config=_recovery_config(),
            model_dir=stage_dir / "models",
        )
        is None
    )
    assert not (stage_dir / "models" / "handoff_choice.json").exists()


def test_the_choosing_kinds_are_the_walk_the_stance_certificate_and_the_recovery():
    assert handoff_choice.HANDOFF_CHOICE_GATE_KINDS == {
        "command_tracking/v1",
        STANCE_HEADING_GATE_KIND,
        RECOVERY_GATE_KIND,
    }
    assert set(handoff_choice.CHOOSER_NAMES) == handoff_choice.HANDOFF_CHOICE_GATE_KINDS
