"""P5: the frozen recover gate, wired into the paths that judge stages.

Before P5 the three judging paths only NAMED the resolver: a
``recover_quality/v1`` stage failed closed everywhere, and nothing ever
called
:func:`~environments.shared.curriculum.gate_resolver.evaluate_recovery_gate_from_resolution`.
These tests pin the wiring and, more importantly, that wiring it up weakened
nothing:

* the reporting path advances a recover stage ONLY through the frozen
  resolution — absence, tampering, staleness, and missing panel evidence are
  each a refusal that names what is wrong;
* the in-training path (SB3 ``CurriculumManager``; the JAX ``check_stage_gate``
  left with the JAX runtime, D-D17) still refuses outright, because it cannot obtain the
  stage directory, the current task fingerprint, or a panel pairable against
  the frozen nulls;
* unknown kinds and ``none/v1`` refuse exactly as before, and the
  ``reward_and_length/v1`` / ``hold_quality/v1`` verdicts are untouched.

The wiring fixtures use synthetic safe masks and an isolated mock profile.
Historical P5 counts test the mechanics only and cannot qualify a current model.
"""

from __future__ import annotations

import ast
import hashlib
import json
import logging
from pathlib import Path
from typing import Any, Sequence

import pytest

from environments.shared.curriculum import CurriculumManager
from environments.shared.curriculum.gate_resolver import (
    build_gate_resolution,
    write_gate_resolution,
)
from environments.shared.curriculum.gate_schema import GATE_SCHEMA_VERSION
from environments.shared.curriculum.recovery_gate import (
    RECOVERY_GATE_KIND,
    RecoveryGateThresholds,
    binomial_lcb,
    paired_difference_lcb,
)
from environments.shared.curriculum.stance_gate import STANCE_GATE_KIND, StancePanel
from environments.shared.file_io import sha256_file
from environments.shared.model_id import ModelId
from environments.shared.recovery_evaluation import (
    RecoveryBinding,
    RecoveryPanelEvidence,
    write_recovery_evidence,
)
from environments.shared.reporting import evaluate_stage_gate

from .handoff_choice_helpers import handoff_pair, record_choice
from .recovery_panel_helpers import HORIZON, recovery_panel, synthetic_judge
from .sb3_sources import steps

VELOCIRAPTOR_MONGOLIENSIS = ModelId("velociraptor_mongoliensis", "anatomical")
TYRANNOSAURUS_REX = ModelId("tyrannosaurus_rex", "anatomical")

# ── The values P5 freezes ────────────────────────────────────────────────
# Derivation record: docs/investigations/TREX_RECOVERY_STAGE_FIRST_RUNS_2026_08.md
# §9 (measured 2026-08-28, ten 40-episode panels) and §4 (P3 calibration).
#
# ``min_recovery_success_lcb = 0.30`` is a DECISION taken by the project owner
# on those measurements (§9.5): the attainable training-schedule LCB is 0.361
# for the 3M policy and 0.338 for the 5M one, against a null UCB95 of 0.072,
# so 0.30 certifies what the stage can actually do today; the plan's
# aspirational 0.725 needs a materially stronger policy.
MIN_RECOVERY_SUCCESS_LCB = 0.30
# ``min_paired_success_delta_lcb = 0.20`` likewise (§9.1): the measured paired
# original policy-minus-statue t bound was +0.365 (3M) and +0.340 (5M) at the training
# schedule, on seeds shared with the frozen null panel.
MIN_PAIRED_SUCCESS_DELTA_LCB = 0.20
#: §4.1: measured re-entry times have p90 = 84 steps, comfortably inside the
#: 100-step window; the dwell is the 1.0 s the §3/§9 panels were judged with.
T_RECOVER_STEPS = 100
DWELL_STEPS = 50
#: §3/§9: every certification panel is 40 episodes on seeds 3042-3081.
MIN_EVAL_EPISODES = 40
PANEL_SEED_START = 3042

#: §9.1, training schedule (165.5 N, 2.0 ± 0.5 s): the statue is 0/40 and the
#: 3M policy is 20/40 — "use 20/40, not 21/40" (§9.5), because the live judge
#: measures one fewer marginal episode than §4.3's offline re-judge.
STATUE_PANEL = (False,) * 40
POLICY_PANEL = (True,) * 20 + (False,) * 20

#: Stand-in for the run's derived task fingerprint.  Its VALUE is arbitrary;
#: what matters is that the same string is recorded by the stage and by the
#: resolution, which is exactly the staleness check the resolver enforces.
TASK_SHA256 = "sha256:" + "a1" * 32

FROZEN_THRESHOLDS = RecoveryGateThresholds(
    min_recovery_success_lcb=MIN_RECOVERY_SUCCESS_LCB,
    t_recover_steps=T_RECOVER_STEPS,
    dwell_steps=DWELL_STEPS,
    min_eval_episodes=MIN_EVAL_EPISODES,
    min_paired_success_delta_lcb=MIN_PAIRED_SUCCESS_DELTA_LCB,
)

#: The stage's ``[curriculum]`` block as P5 freezes it: the same numbers the
#: resolution carries, because the gate refuses when the two disagree.
RECOVERY_CURRICULUM: dict[str, Any] = {
    "gate_schema_version": GATE_SCHEMA_VERSION,
    "gate_kind": RECOVERY_GATE_KIND,
    "min_recovery_success_lcb": MIN_RECOVERY_SUCCESS_LCB,
    "recovery_t_recover_steps": T_RECOVER_STEPS,
    "recovery_dwell_steps": DWELL_STEPS,
    "min_paired_success_delta_lcb": MIN_PAIRED_SUCCESS_DELTA_LCB,
    "min_eval_episodes": MIN_EVAL_EPISODES,
}


@pytest.fixture(autouse=True)
def _synthetic_judge(monkeypatch):
    monkeypatch.setattr(
        "environments.shared.recovery_calibration.load_recovery_calibration", lambda model_id: synthetic_judge()
    )


def _null_evidence(successes: Sequence[bool] = STATUE_PANEL) -> RecoveryPanelEvidence:
    return recovery_panel(successes, controller_id="zero_action")


def _freeze_resolution(
    stage_dir: Path,
    *,
    task_sha256: str = TASK_SHA256,
    null_successes: Sequence[bool] = STATUE_PANEL,
) -> dict[str, Any]:
    resolution = build_gate_resolution(
        task_fingerprint={"task_sha256": task_sha256, "species": "tyrannosaurus_rex", "embodiment": "anatomical"},
        thresholds=FROZEN_THRESHOLDS,
        null_evidence={
            "zero_action": _null_evidence(null_successes),
            "brace": recovery_panel(null_successes, controller_id="brace"),
        },
        panel_seed_start=PANEL_SEED_START,
        evaluation_spec=synthetic_judge(task_sha256).evaluation_spec(),
        null_provenance={"brace": {"held_action": [0.0, 0.0, 0.0]}},
    )
    write_gate_resolution(stage_dir, resolution)
    return resolution


def _reseal(stage_dir: Path, resolution: dict[str, Any]) -> None:
    """Rewrite a resolution with a VALID integrity hash over edited contents.

    Used to reach the checks that live past the hash: a record can be
    internally consistent and still be unusable.
    """
    payload = {key: value for key, value in resolution.items() if key != "resolution_sha256"}
    digest = hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    ).hexdigest()
    payload["resolution_sha256"] = f"sha256:{digest}"
    write_gate_resolution(stage_dir, payload)


def _stage_dir(
    tmp_path: Path,
    *,
    resolution: bool = True,
    fingerprint: bool = True,
    stage_task_sha256: str = TASK_SHA256,
    resolution_task_sha256: str = TASK_SHA256,
    chosen: bool = True,
    successes: Sequence[bool] = POLICY_PANEL,
    choice_curriculum: "dict[str, Any] | None" = None,
) -> Path:
    """A recover stage directory as the trainer leaves it.

    With *chosen* (and a resolution), its ``robust_best_model`` pair and the
    handoff choice that names it (decision D-D80), made under the gate of
    *choice_curriculum* (default :data:`RECOVERY_CURRICULUM`), the stage's
    task and the frozen resolution.
    """
    stage_dir = tmp_path / "02_recover"
    stage_dir.mkdir(parents=True, exist_ok=True)
    (stage_dir / "stage_config.json").write_text(
        json.dumps({"stage": "recover", "env_kwargs": {"max_episode_steps": HORIZON}}), encoding="utf-8"
    )
    if fingerprint:
        # What config.save_stage_config writes beside the stage config.
        (stage_dir / "task_fingerprint.json").write_text(
            json.dumps({"schema": "mesozoic.task-fingerprint/v2", "task_sha256": stage_task_sha256}, indent=2) + "\n",
            encoding="utf-8",
        )
    if resolution:
        frozen = _freeze_resolution(stage_dir, task_sha256=resolution_task_sha256)
        if chosen:
            checkpoint, stats = handoff_pair(stage_dir)
            binding = RecoveryBinding.from_resolution(
                frozen, checkpoint_sha256=sha256_file(checkpoint), normalization_sha256=sha256_file(stats)
            )
            write_recovery_evidence(stage_dir, recovery_panel(successes, binding=binding))
            record_choice(
                stage_dir,
                RECOVERY_CURRICULUM if choice_curriculum is None else choice_curriculum,
                model_id=TYRANNOSAURUS_REX,
                stage="recover",
                task_sha256=stage_task_sha256,
                episodes=len(POLICY_PANEL),
                plan={"required_nulls": ["zero_action", "brace"]},
                extra={"resolution_sha256": frozen["resolution_sha256"]},
            )
    return stage_dir


def _successes_by_seed(successes: Sequence[bool] = POLICY_PANEL, *, seed_start: int = PANEL_SEED_START):
    return {seed_start + index: bool(success) for index, success in enumerate(successes)}


def _judge(stage_dir: "Path | None", successes, curriculum=None, stage_results=None):
    return evaluate_stage_gate(
        dict(RECOVERY_CURRICULUM if curriculum is None else curriculum),
        stage_results or {},
        stage="recover",
        stage_dir=stage_dir,
        recovery_successes_by_seed=successes,
    )


class TestRollPolicyPanel:
    """The panel roller enforces — not merely asserts — the frozen procedure."""

    def _wire(self, monkeypatch, tmp_path, *, null_successes=STATUE_PANEL, task_sha=TASK_SHA256):
        from environments.shared.harnesses import freeze_recovery_gate as fz

        stage_dir = _stage_dir(tmp_path, stage_task_sha256=task_sha)
        monkeypatch.setattr(fz, "stage_task_fingerprint", lambda model_id, stage: {"task_sha256": TASK_SHA256})

        class FakeEnv:
            action_space = None
            closed = False

            def close(self):
                FakeEnv.closed = True

        FakeEnv.closed = False
        monkeypatch.setattr(fz, "build_env", lambda model_id, stage: FakeEnv())
        monkeypatch.setattr(fz, "policy_controller", lambda *a, **k: lambda obs: obs)
        rolled: dict[str, Any] = {}

        def fake_roll(env, predict, **kwargs):
            rolled.update(kwargs)
            return RecoveryPanelEvidence("policy", (), (), kwargs["safe_set"])

        monkeypatch.setattr(fz, "roll_recovery_panel", fake_roll)
        return fz, stage_dir, rolled, FakeEnv

    def test_rolls_exactly_the_frozen_procedure(self, monkeypatch, tmp_path):
        from environments.shared.recovery_evaluation import (
            CALIBRATED_HEIGHT_REFERENCE_M,
            CALIBRATED_POSTURE_ONLY,
        )

        fz, stage_dir, rolled, FakeEnv = self._wire(monkeypatch, tmp_path)
        checkpoint, stats = handoff_pair(stage_dir)
        evidence = fz.roll_policy_panel(stage_dir, checkpoint, stats, model_id=TYRANNOSAURUS_REX)
        assert evidence.binding == RecoveryBinding.from_resolution(
            json.loads((stage_dir / "gate_resolution.json").read_text()),
            checkpoint_sha256=sha256_file(checkpoint),
            normalization_sha256=sha256_file(stats),
        )
        assert evidence.controller_id == "policy"
        # The pairing domain is the frozen nulls' panel, not a caller choice.
        assert rolled["episodes"] == len(STATUE_PANEL)
        assert rolled["seed"] == PANEL_SEED_START
        assert rolled["t_recover_steps"] == T_RECOVER_STEPS
        assert rolled["dwell_steps"] == DWELL_STEPS
        assert rolled["safe_set"] == dict(CALIBRATED_POSTURE_ONLY)
        assert rolled["height_reference"] == CALIBRATED_HEIGHT_REFERENCE_M
        assert FakeEnv.closed is True

    def test_a_null_frozen_under_a_different_judge_refuses(self, monkeypatch, tmp_path):
        # The safe set lives OUTSIDE task identity, so a recalibration would
        # not trip the resolver's staleness check — pairing a new-judge
        # policy panel against old-judge nulls must refuse instead.
        from environments.shared.curriculum.gate_resolver import GateResolutionError

        fz, stage_dir, rolled, _ = self._wire(monkeypatch, tmp_path)
        resolution = json.loads((stage_dir / "gate_resolution.json").read_text())
        resolution["null_manifest"]["zero_action"]["safe_set"] = {"height": 1.0}
        _reseal(stage_dir, resolution)

        with pytest.raises(GateResolutionError, match="different safe set"):
            fz.roll_policy_panel(stage_dir, "policy.zip", "vecnorm.pkl", model_id=TYRANNOSAURUS_REX)
        assert not rolled

    def test_missing_frozen_schedules_block_before_rolling(self, monkeypatch, tmp_path):
        from environments.shared.curriculum.gate_resolver import GateResolutionError

        fz, stage_dir, rolled, _ = self._wire(monkeypatch, tmp_path)
        resolution = json.loads((stage_dir / "gate_resolution.json").read_text())
        del resolution["push_schedules_by_seed"]
        _reseal(stage_dir, resolution)
        with pytest.raises(GateResolutionError, match="missing frozen push schedules"):
            fz.roll_policy_panel(stage_dir, "policy.zip", "vecnorm.pkl", model_id=TYRANNOSAURUS_REX)
        assert not rolled

    def test_a_rehearsal_freeze_refuses_before_rolling(self, monkeypatch, tmp_path):
        from environments.shared.curriculum.gate_resolver import GateResolutionError

        fz, stage_dir, rolled, _ = self._wire(monkeypatch, tmp_path)
        _freeze_resolution(stage_dir, null_successes=STATUE_PANEL[:3])

        with pytest.raises(GateResolutionError, match="rehearsal"):
            fz.roll_policy_panel(stage_dir, "policy.zip", "vecnorm.pkl", model_id=TYRANNOSAURUS_REX)
        assert not rolled

    def test_a_stage_trained_on_a_different_task_refuses(self, monkeypatch, tmp_path):
        # The stage dir's RECORDED fingerprint is what the gate will judge
        # by; disagreeing with the derived one means the panel would be
        # wasted on a verdict the gate refuses anyway.
        from environments.shared.curriculum.gate_resolver import GateResolutionError

        fz, stage_dir, rolled, _ = self._wire(monkeypatch, tmp_path, task_sha="f" * 64)

        with pytest.raises(GateResolutionError, match="different task"):
            fz.roll_policy_panel(stage_dir, "policy.zip", "vecnorm.pkl", model_id=TYRANNOSAURUS_REX)
        assert not rolled


class TestNotebookRecoveryFlowPin:
    """Cell-level pin: the notebook's recover-stage flow stays freeze->train->panel->verdict.

    Re-pinned for the behavior-chain loop (BEHAVIOR_RECIPES_PLAN §4.7, Phase A
    WS5): the opt-in ``===== RECOVERY STAGE`` cell and its RUN_RECOVERY_STAGE knob
    are gone — the recover stage runs when BEHAVIOR's chain includes it (``"recover"`` on a
    model with a recover stage, decision D-D35) and its verdict is enforced like any node's.
    The flow now lives inside the loop's ``for NODE in CHAIN:`` body, keyed on the
    FROZEN_NULL_GATE_KINDS set rather than on the id ``"recover"``, so a second
    frozen-null kind would get the same pre-registration without a new branch.
    """

    def test_cell_order_and_gate_evidence_wiring(self):
        Path(__file__).resolve().parents[3]
        code_cells = list(steps().values())
        assert not any("RUN_RECOVERY_STAGE" in cell for cell in code_cells), (
            "RUN_RECOVERY_STAGE is back: the recover stage is a chain node under BEHAVIOR, not an opt-in pilot"
        )
        chain_cells = [cell for cell in code_cells if "# ===== BEHAVIOR CHAIN LOOP =====" in cell]
        assert len(chain_cells) == 1, "sb3_training.ipynb lost its behavior chain loop cell"
        src = chain_cells[0]
        loops = [
            node
            for node in ast.parse(src).body
            if isinstance(node, ast.For)
            and isinstance(node.target, ast.Name)
            and node.target.id == "NODE"
            and isinstance(node.iter, ast.Name)
            and node.iter.id == "CHAIN"
        ]
        assert len(loops) == 1, "expected exactly one `for NODE in CHAIN:` loop"
        body = ast.get_source_segment(src, loops[0])
        freeze_at = body.index("freeze_recovery_gate(")
        train_at = body.index("train_stage(")
        panel_at = body.index("roll_policy_panel(")
        gate_at = body.index("recovery_successes_by_seed=")
        assert freeze_at < train_at < panel_at < gate_at, (
            "the chain loop must freeze BEFORE training (pre-registration), roll the panel "
            "after training, and pass its successes into generate_stage_artifacts"
        )
        # The freeze is keyed on the gate-kind SET, never on the node's id.
        freeze_guards = [
            node
            for node in ast.walk(loops[0])
            if isinstance(node, ast.If)
            and any(isinstance(n, ast.Name) and n.id == "FROZEN_NULL_GATE_KINDS" for n in ast.walk(node.test))
            and "freeze_recovery_gate(" in ast.get_source_segment(src, node)
        ]
        assert freeze_guards, "the freeze must sit under an `if` whose test names FROZEN_NULL_GATE_KINDS"
        assert '== "recover"' not in src, "the frozen-null flow is keyed on FROZEN_NULL_GATE_KINDS, not on the id"


class TestSharedEntryPointReachesTheFrozenGate:
    """generate_stage_artifacts/_apply_stage_gate must forward both inputs.

    Before Phase G, the one shared gate call site dropped ``stage_dir`` and
    had no way to carry the pushed panel, so every recover verdict was the
    fail-closed no-stage_dir refusal regardless of any frozen resolution on
    disk (gap review EE2).
    """

    def _apply(self, stage_dir, successes):
        from environments.shared.reporting.stage_artifacts import _apply_stage_gate

        stage_results: dict[str, Any] = {}
        _apply_stage_gate(
            stage="recover",
            stage_config={"curriculum_kwargs": dict(RECOVERY_CURRICULUM)},
            stage_results=stage_results,
            stance_report=None,
            stage_dir=stage_dir,
            recovery_successes_by_seed=successes,
            model_id=TYRANNOSAURUS_REX,
        )
        return stage_results

    def test_a_frozen_resolution_and_passing_panel_advance(self, tmp_path):
        stage_dir = _stage_dir(tmp_path)
        results = self._apply(stage_dir, _successes_by_seed())
        assert results["gate_passed"] is True
        assert results["publication_gate_passed"] is True
        from environments.shared.reporting.formatting import stage_metric_values

        assert results["recovery_episodes"] == len(_successes_by_seed())
        assert results["recovery_successes"] == sum(_successes_by_seed().values())
        assert results["recovery_success_lcb"] >= MIN_RECOVERY_SUCCESS_LCB
        assert results["recovery_paired_delta_lcb"] >= MIN_PAIRED_SUCCESS_DELTA_LCB
        for target in ("summary", "csv"):
            projected = stage_metric_values(results, target=target)
            assert projected["recovery_success_lcb"] == round(results["recovery_success_lcb"], 4)
        assert results["gate_failures"] == []

    def test_a_failing_panel_records_the_criterion(self, tmp_path):
        stage_dir = _stage_dir(tmp_path, successes=STATUE_PANEL)
        results = self._apply(stage_dir, _successes_by_seed(STATUE_PANEL))
        assert results["gate_passed"] is False
        assert any("lcb" in failure.lower() for failure in results["gate_failures"])

    def test_no_panel_still_fails_closed(self, tmp_path):
        stage_dir = _stage_dir(tmp_path)
        results = self._apply(stage_dir, None)
        assert "recovery_episodes" not in results
        assert results["gate_passed"] is False

    def test_no_stage_dir_still_fails_closed(self):
        results = self._apply(None, _successes_by_seed())
        assert results["gate_passed"] is False


class TestFrozenValuesAreTheMeasuredOnes:
    """The fixtures reproduce §9, so the wiring is tested on real numbers."""

    def test_the_measured_panel_clears_the_thresholds_with_binary_bounds(self):
        assert binomial_lcb(20, 40) == pytest.approx(0.361, abs=5e-4)
        paired = [1.0] * 20 + [0.0] * 20  # policy 20/40 against a 0/40 statue
        assert paired_difference_lcb(paired) == pytest.approx(0.24992051)
        # Attainable, which is the whole point of the P5 decision.
        assert binomial_lcb(20, 40) > MIN_RECOVERY_SUCCESS_LCB
        assert paired_difference_lcb(paired) > MIN_PAIRED_SUCCESS_DELTA_LCB


class TestReportingPathJudgesThroughTheFrozenResolution:
    """``reporting.gates`` is the path that can reach the frozen evidence."""

    def test_a_valid_resolution_and_passing_panel_advances(self, tmp_path):
        passed, failures = _judge(_stage_dir(tmp_path), _successes_by_seed())
        assert passed is True
        assert failures == []

    def test_judge_and_csv_share_resets_but_recheck_each_frozen_record(self, tmp_path, monkeypatch):
        from environments.shared import config
        from environments.shared.recovery_evidence import verified_schedules

        stage = _stage_dir(tmp_path)
        builds = []
        build = config.build_env

        def counted_build(model, stage):
            builds.append((model, stage))
            return build(model, stage)

        monkeypatch.setattr(config, "build_env", counted_build)
        assert _judge(stage, _successes_by_seed()) == (True, [])
        assert builds == [(TYRANNOSAURUS_REX, "recover")]
        resolution = json.loads((stage / "gate_resolution.json").read_text())
        resolution["push_schedules_by_seed"]["3042"][0]["force_n"] *= 0.5
        with pytest.raises(ValueError, match="schedule differs"):
            verified_schedules(resolution, range(3042, 3082), dwell_steps=50)
        assert len(builds) == 1

    @pytest.mark.parametrize("change", ["missing", "missing_seed", "empty", "swapped_seed"])
    def test_freeze_requires_a_matching_schedule_from_each_null(self, change):
        from environments.shared.curriculum.gate_resolver import GateResolutionError

        brace = recovery_panel(STATUE_PANEL, controller_id="brace")
        if change == "missing":
            brace.schedules.clear()
        elif change == "missing_seed":
            del brace.schedules[PANEL_SEED_START]
        elif change == "empty":
            brace.schedules[PANEL_SEED_START] = ()
        else:
            brace.schedules[PANEL_SEED_START] = brace.schedules[PANEL_SEED_START + 1]
        with pytest.raises(GateResolutionError, match="schedule"):
            build_gate_resolution(
                task_fingerprint={"task_sha256": TASK_SHA256, **TYRANNOSAURUS_REX.record()},
                thresholds=FROZEN_THRESHOLDS,
                null_evidence={"zero_action": _null_evidence(), "brace": brace},
                panel_seed_start=PANEL_SEED_START,
                evaluation_spec=synthetic_judge().evaluation_spec(),
            )

    @pytest.mark.parametrize("change", ["missing_seed", "missing_shove", "swapped_seed"])
    def test_rehashed_schedule_cannot_drop_a_seed_or_shove(self, tmp_path, monkeypatch, change):
        from environments.shared.curriculum.gate_resolver import (
            GateResolutionError,
            evaluate_recovery_gate_from_resolution,
        )
        from environments.shared.harnesses import freeze_recovery_gate as producer
        from environments.shared.recovery_evidence import read_policy_recovery_panel

        monkeypatch.setattr(producer, "stage_task_fingerprint", lambda *_: {"task_sha256": TASK_SHA256})
        stage = _stage_dir(tmp_path)
        path = stage / "gate_resolution.json"
        resolution = json.loads(path.read_text())
        schedules = resolution["push_schedules_by_seed"]
        if change == "missing_seed":
            del schedules["3042"]
        elif change == "missing_shove":
            schedules["3042"].pop()
        else:
            schedules["3042"] = schedules["3043"]
        _reseal(stage, resolution)
        resolution = json.loads(path.read_text())
        with pytest.raises(GateResolutionError, match="schedule"):
            producer.validate_recovery_resolution(stage, model_id=TYRANNOSAURUS_REX)
        with pytest.raises(GateResolutionError, match="schedule"):
            evaluate_recovery_gate_from_resolution(
                stage, current_task_sha256=TASK_SHA256, policy_successes_by_seed=_successes_by_seed()
            )
        checkpoint, stats = handoff_pair(stage)
        pair = {"checkpoint_sha256": sha256_file(checkpoint), "normalization_sha256": sha256_file(stats)}
        binding = RecoveryBinding.from_resolution(resolution, **pair)
        write_recovery_evidence(stage, recovery_panel(POLICY_PANEL, binding=binding))
        with pytest.raises(ValueError, match="schedule"):
            read_policy_recovery_panel(
                stage,
                resolution=resolution,
                **pair,
                horizon=HORIZON,
                panel_seed_start=PANEL_SEED_START,
            )

    def test_live_gate_requires_supporting_shoves_and_matching_outcomes(self, tmp_path):
        stage = _stage_dir(tmp_path)
        passed, failures = _judge(stage, _successes_by_seed([True] * len(POLICY_PANEL)))
        assert not passed and any("disagree with the saved panel" in failure for failure in failures)
        (stage / "recovery_shoves_policy.csv").unlink()
        passed, failures = _judge(stage, _successes_by_seed())
        assert not passed and any("recovery_shoves_policy.csv is missing" in failure for failure in failures)

    def test_a_panel_below_the_frozen_lcb_refuses_naming_the_criterion(self, tmp_path):
        # 9/40 — the LCB is 0.123, under the frozen 0.30, and the paired LCB
        # is under 0.20 as well: both criteria must name themselves.
        weak = (True,) * 9 + (False,) * 31
        passed, failures = _judge(_stage_dir(tmp_path, successes=weak), _successes_by_seed(weak))
        assert passed is False
        assert any("recovery_success_lcb" in failure for failure in failures)
        assert any("paired_success_delta_lcb" in failure for failure in failures)

    def test_a_missing_resolution_refuses(self, tmp_path):
        passed, failures = _judge(_stage_dir(tmp_path, resolution=False), _successes_by_seed())
        assert passed is False
        assert any("have not been measured" in failure for failure in failures)

    def test_a_tampered_resolution_refuses(self, tmp_path):
        stage_dir = _stage_dir(tmp_path)
        path = stage_dir / "gate_resolution.json"
        record = json.loads(path.read_text(encoding="utf-8"))
        # The edit a tamperer would make: loosen the bar, keep the hash.
        record["capability_spec"]["min_recovery_success_lcb"] = 0.01
        path.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")

        passed, failures = _judge(stage_dir, _successes_by_seed())
        assert passed is False
        assert any("integrity hash" in failure for failure in failures)

    def test_a_task_sha256_mismatch_refuses_and_demands_recalibration(self, tmp_path):
        stage_dir = _stage_dir(tmp_path, resolution_task_sha256="sha256:" + "b2" * 32)
        passed, failures = _judge(stage_dir, _successes_by_seed())
        assert passed is False
        assert any("Recalibrate" in failure for failure in failures)

    def test_a_stage_with_no_recorded_task_refuses(self, tmp_path):
        """An uncomparable task is treated as a stale one, never as a match."""
        stage_dir = _stage_dir(tmp_path, fingerprint=False)
        passed, failures = _judge(stage_dir, _successes_by_seed())
        assert passed is False
        assert any("records no task fingerprint" in failure for failure in failures)

    def test_the_task_may_also_be_read_from_the_stage_config_snapshot(self, tmp_path):
        """``save_stage_config`` writes it twice; either one answers."""
        stage_dir = _stage_dir(tmp_path, fingerprint=False)
        (stage_dir / "stage_config.json").write_text(
            json.dumps(
                {
                    "stage": "recover",
                    "env_kwargs": {"max_episode_steps": HORIZON},
                    "task_fingerprint": {"task_sha256": TASK_SHA256},
                }
            )
            + "\n",
            encoding="utf-8",
        )
        passed, failures = _judge(stage_dir, _successes_by_seed())
        assert (passed, failures) == (True, [])

    def test_absent_panel_evidence_refuses_rather_than_counting_as_success(self, tmp_path):
        passed, failures = _judge(_stage_dir(tmp_path), None)
        assert passed is False
        assert any("no pushed-panel evidence" in failure for failure in failures)

    def test_an_empty_panel_refuses(self, tmp_path):
        passed, failures = _judge(_stage_dir(tmp_path), {})
        assert passed is False
        assert any("carried no episodes" in failure for failure in failures)

    def test_a_caller_that_passes_no_stage_dir_refuses(self, tmp_path):
        """The default call site cannot reach a resolution, so it must refuse."""
        passed, failures = evaluate_stage_gate(
            dict(RECOVERY_CURRICULUM),
            {"best_model_reward": 1e9},
            stage="recover",
        )
        assert passed is False
        assert any("no stage_dir" in failure for failure in failures)

    def test_a_panel_on_other_seeds_cannot_be_paired_and_refuses(self, tmp_path):
        """Pairing is the estimand: unshared seeds are a defect, not a subset."""
        passed, failures = _judge(_stage_dir(tmp_path), _successes_by_seed(seed_start=9000))
        assert passed is False
        assert any("do not match the frozen null panel seeds" in failure for failure in failures)

    def test_a_short_panel_cannot_be_paired_and_refuses(self, tmp_path):
        passed, failures = _judge(_stage_dir(tmp_path), _successes_by_seed(POLICY_PANEL[:10]))
        assert passed is False
        assert any("do not match the frozen null panel seeds" in failure for failure in failures)

    def test_a_panel_under_the_frozen_panel_size_refuses(self, tmp_path):
        """Even a perfect 10/10 is refused: the bound's power needs 40."""
        stage_dir = _stage_dir(tmp_path, resolution=False)
        _freeze_resolution(stage_dir, null_successes=STATUE_PANEL[:10])
        passed, failures = _judge(stage_dir, _successes_by_seed((True,) * 10))
        assert passed is False
        assert any("min_eval_episodes 40" in failure for failure in failures)

    def test_an_unreadable_resolution_refuses_instead_of_raising(self, tmp_path):
        stage_dir = _stage_dir(tmp_path)
        (stage_dir / "gate_resolution.json").write_text("{not json at all", encoding="utf-8")
        passed, failures = _judge(stage_dir, _successes_by_seed())
        assert passed is False
        assert any("could not be read" in failure for failure in failures)

    def test_a_structurally_incomplete_spec_refuses_instead_of_raising(self, tmp_path):
        """Internally consistent is not the same as usable."""
        stage_dir = _stage_dir(tmp_path, resolution=False)
        resolution = _freeze_resolution(stage_dir)
        del resolution["capability_spec"]["min_eval_episodes"]
        _reseal(stage_dir, resolution)
        curriculum = {key: value for key, value in RECOVERY_CURRICULUM.items() if key != "min_eval_episodes"}
        passed, failures = _judge(stage_dir, _successes_by_seed(), curriculum=curriculum)
        assert passed is False
        assert any("capability_spec" in failure for failure in failures)

    def test_a_config_edited_away_from_the_frozen_spec_refuses(self, tmp_path):
        """Judging by the frozen record must not silently ignore the config."""
        curriculum = dict(RECOVERY_CURRICULUM, min_recovery_success_lcb=0.725)
        passed, failures = _judge(_stage_dir(tmp_path), _successes_by_seed(), curriculum=curriculum)
        assert passed is False
        assert any("Re-resolve the gate" in failure for failure in failures)

    def test_a_declared_reward_rail_is_enforced_as_an_extra_conjunct(self, tmp_path):
        """The frozen spec has no rail, so a declared one is checked here."""
        curriculum = dict(RECOVERY_CURRICULUM, min_avg_reward=1000.0)
        stage_dir = _stage_dir(tmp_path, choice_curriculum=curriculum)
        passed, failures = _judge(stage_dir, _successes_by_seed(), curriculum=curriculum, stage_results={})
        assert passed is False
        assert any("no reward measurement" in failure for failure in failures)

        passed, failures = _judge(
            stage_dir,
            _successes_by_seed(),
            curriculum=curriculum,
            stage_results={"best_model_reward": 500.0},
        )
        assert passed is False
        assert any("recovery rail" in failure for failure in failures)

        passed, failures = _judge(
            stage_dir,
            _successes_by_seed(),
            curriculum=curriculum,
            stage_results={"best_model_reward": 2900.0},
        )
        assert (passed, failures) == (True, [])

    @pytest.mark.parametrize("elsewhere", ["best_eval_reward", "mean_reward"])
    def test_a_rail_reads_only_the_handed_on_checkpoints_reward(self, tmp_path, elsewhere):
        """The in-training peak and the final checkpoint's reward do not measure the pair the panel rolled."""
        curriculum = dict(RECOVERY_CURRICULUM, min_avg_reward=1000.0)
        passed, failures = _judge(
            _stage_dir(tmp_path, choice_curriculum=curriculum),
            _successes_by_seed(),
            curriculum=curriculum,
            stage_results={elsewhere: 2900.0},
        )
        assert passed is False
        assert len(failures) == 1 and "no reward measurement is available" in failures[0]
        assert "the handed-on checkpoint was not evaluated" in failures[0]

    def test_a_rail_cannot_rescue_a_failing_recovery_verdict(self, tmp_path):
        """The rail only ever refuses; it never advances anything."""
        curriculum = dict(RECOVERY_CURRICULUM, min_avg_reward=1000.0)
        passed, _ = _judge(
            _stage_dir(tmp_path),
            _successes_by_seed(STATUE_PANEL),
            curriculum=curriculum,
            stage_results={"best_model_reward": 1e9},
        )
        assert passed is False


class TestReportingPathStillFailsClosedElsewhere:
    """Wiring the resolver in must not soften any other branch."""

    def test_an_unknown_kind_still_refuses_even_with_full_evidence(self, tmp_path):
        passed, failures = _judge(
            _stage_dir(tmp_path),
            _successes_by_seed(),
            curriculum={"gate_schema_version": GATE_SCHEMA_VERSION, "gate_kind": "made_up/v9"},
        )
        assert passed is False
        assert any("unknown gate_kind" in failure for failure in failures)

    def test_none_v1_still_refuses_even_with_full_evidence(self, tmp_path):
        passed, failures = _judge(
            _stage_dir(tmp_path),
            _successes_by_seed(),
            curriculum={"gate_schema_version": GATE_SCHEMA_VERSION, "gate_kind": "none/v1"},
        )
        assert passed is False
        assert any("non-advancing pilot" in failure for failure in failures)

    def test_an_undeclared_gate_still_refuses(self, tmp_path):
        passed, failures = _judge(_stage_dir(tmp_path), _successes_by_seed(), curriculum={})
        assert passed is False
        assert any("declares no gate_kind" in failure for failure in failures)

    def test_reward_and_length_is_unaffected_by_the_new_arguments(self, tmp_path):
        curriculum = {
            "gate_schema_version": GATE_SCHEMA_VERSION,
            "gate_kind": "reward_and_length/v1",
            "min_avg_reward": 1950.0,
        }
        without = evaluate_stage_gate(curriculum, {"best_model_reward": 2000.0}, stage=1)
        with_new = evaluate_stage_gate(
            curriculum,
            {"best_model_reward": 2000.0},
            stage=1,
            stage_dir=_stage_dir(tmp_path),
            recovery_successes_by_seed=_successes_by_seed(),
        )
        assert without == (True, [])
        assert with_new == without

        below = evaluate_stage_gate(
            curriculum,
            {"best_model_reward": 1000.0},
            stage=1,
            stage_dir=_stage_dir(tmp_path),
            recovery_successes_by_seed=_successes_by_seed(),
        )
        assert below[0] is False

    def test_stance_quality_is_unaffected_by_the_new_arguments(self, tmp_path):
        curriculum = {"gate_schema_version": GATE_SCHEMA_VERSION, "gate_kind": STANCE_GATE_KIND}
        report = {"gate_kind": STANCE_GATE_KIND, "passed": True}
        without = evaluate_stage_gate(curriculum, {}, stage=1, stance_report=report)
        with_new = evaluate_stage_gate(
            curriculum,
            {},
            stage=1,
            stance_report=report,
            stage_dir=_stage_dir(tmp_path),
            recovery_successes_by_seed=_successes_by_seed(),
        )
        assert without == (True, [])
        assert with_new == without

        # And a hold stage with no panel still refuses, resolution or not.
        missing = evaluate_stage_gate(
            curriculum,
            {},
            stage=1,
            stage_dir=_stage_dir(tmp_path),
            recovery_successes_by_seed=_successes_by_seed(),
        )
        assert missing[0] is False
        assert any("no hold panel was measured" in failure for failure in missing[1])


def _manager(gate_kind: str, **threshold_fields: Any) -> CurriculumManager:
    return CurriculumManager(
        model_id=VELOCIRAPTOR_MONGOLIENSIS,
        stage_thresholds={
            1: dict(
                {"gate_kind": gate_kind, "min_eval_episodes": 1, "required_consecutive": 1},
                **threshold_fields,
            )
        },
    )


class TestInTrainingManagerRefusesRecovery:
    """The SB3 curriculum callback cannot reach the frozen evidence."""

    def test_it_refuses_even_when_a_valid_resolution_exists_on_disk(self, tmp_path):
        """The manager knows a species and a stage number, not a directory."""
        _stage_dir(tmp_path)  # a perfectly good frozen resolution, unreachable
        manager = _manager(RECOVERY_GATE_KIND)
        for _ in range(5):
            assert not manager.should_advance([1e9] * 10, [1000.0] * 10)
        assert manager.summary()["consecutive_passes"][1] == 0

    def test_the_refusal_names_every_input_the_path_lacks(self, caplog):
        manager = _manager(RECOVERY_GATE_KIND)
        with caplog.at_level(logging.ERROR, logger="environments.shared.curriculum.manager"):
            assert not manager.should_advance([1e9] * 10, [1000.0] * 10)
        assert RECOVERY_GATE_KIND in caplog.text
        assert "cannot evaluate" in caplog.text
        assert "gate_resolution.json" in caplog.text
        assert "task_sha256" in caplog.text
        assert "3042-3081" in caplog.text

    def test_an_unknown_kind_still_refuses(self):
        manager = _manager("made_up/v9")
        for _ in range(5):
            assert not manager.should_advance([1e9] * 10, [1000.0] * 10)

    def test_none_v1_still_refuses(self):
        manager = _manager("none/v1")
        for _ in range(5):
            assert not manager.should_advance([1e9] * 10, [1000.0] * 10)

    def test_reward_and_length_still_advances(self):
        manager = _manager("reward_and_length/v1", min_avg_reward=100.0)
        assert manager.should_advance([150.0] * 10, [1000.0] * 10)

    def test_stance_quality_still_advances(self):
        manager = _manager(
            STANCE_GATE_KIND,
            min_full_horizon_fraction=0.9,
            max_unsupported_duty=0.05,
            max_unsupported_duty_ucb=0.08,
            min_eval_episodes=10,
        )
        panel = StancePanel(
            n_episodes=10,
            full_horizon_fraction=1.0,
            mean_reward=3000.0,
            n_duty_episodes=10,
            mean_unsupported_duty=0.01,
            unsupported_duty_ucb=0.02,
        )
        assert manager.should_advance([3000.0] * 10, [1000.0] * 10, None, panel)
