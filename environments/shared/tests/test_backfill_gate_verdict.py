"""Tests for environments.shared.scripts.backfill_gate_verdict — re-deriving a verdict from evidence.

Decision D-A6: a stage directory judged before Phase A carries no
``gate_verdict.json``; the tool re-derives one from the evidence the
directory already holds, refusing every missing input.  Decision D-A22: the
verdict records the gate configuration it was judged under — the block
``stage_config.json`` recorded by default (``--gate recorded``), the
checkout's current block under ``--gate current`` — so reuse rule 7 can
compare it.  A pre-D-A22 verdict (no ``gate_sha256``) is re-derived with
``--force``.

SB3-free: the handoff pair is a pair of opaque files (the tool hashes them,
it never loads them) and the evidence is the production writer's
``evaluation_selected.csv`` bound to that pair.
"""

from __future__ import annotations

import csv
import json
import logging
from pathlib import Path
from typing import Any

import pytest

from environments.shared.config import load_all_stages
from environments.shared.curriculum.gate_schema import gate_config_sha256, gate_config_view
from environments.shared.model_id import ModelId
from environments.shared.result_bundle import GATE_VERDICT_FILENAME, read_gate_verdict, sha256_file
from environments.shared.scripts.backfill_gate_verdict import (
    BACKFILL_JUDGED_BY,
    SELECTED_EVIDENCE_CSV,
    BackfillError,
    backfill_gate_verdict,
    main,
)

TASK = "sha256:" + "5" * 64
BRACHIOSAURUS_ALTITHORAX = ModelId("brachiosaurus_altithorax", "anatomical")
DIBOTHROSUCHUS_ELAPHROS = ModelId("dibothrosuchus_elaphros", "anatomical")

#: The block the fixture directory recorded as its ``[curriculum]``: a
#: ``reward_and_length/v1`` gate the evidence below passes, plus schedule
#: and collapse keys that are not the gate.
RECORDED_CURRICULUM: dict[str, Any] = {
    "gate_kind": "reward_and_length/v1",
    "gate_schema_version": 1,
    "timesteps": 1_000,
    "min_avg_reward": 100,
    "min_avg_episode_length": 500,
    "required_consecutive": 3,
    "collapse_patience": 10,
}


#: The hunting gate (plan §4.4) as a recorded block: the bar, its panel size
#: and the reward rail.  The kind was deleted with the hunt nodes (decision
#: D-D59), so a directory that recorded it is refused, never re-judged.
TASK_SUCCESS_CURRICULUM: dict[str, Any] = {
    "gate_kind": "task_success/v1",
    "gate_schema_version": 1,
    "min_success_lcb": 0.5,
    "min_eval_episodes": 30,
    "min_avg_reward": 361.0,
    "required_consecutive": 3,
}


@pytest.fixture
def legacy_checkout_gate(monkeypatch):
    """Serve the Dibothrosuchus thresholds just before the move to six headings (D-D74)."""
    from environments.shared import config as config_module

    current = {**RECORDED_CURRICULUM, "min_avg_reward": 1500.0, "min_avg_episode_length": 950}

    def stages(model_id):
        assert model_id == DIBOTHROSUCHUS_ELAPHROS
        return {1: {"curriculum_kwargs": current}}

    monkeypatch.setattr(config_module, "load_all_stages", stages)
    return current


def _stage_dir(
    tmp_path: Path,
    *,
    curriculum: dict[str, Any] | None = None,
    evidence: bool = True,
    model_id: ModelId = DIBOTHROSUCHUS_ELAPHROS,
    stage: int | str = 1,
) -> Path:
    """A pre-Phase-A hold directory with the recorded config, handoff pair and selected CSV evidence."""
    stage_dir = tmp_path / "20260801_120000" / "stage1"
    models = stage_dir / "models"
    models.mkdir(parents=True)
    checkpoint = models / "best_model.zip"
    checkpoint.write_bytes(b"policy weights")
    normalization = models / "best_model_vecnorm.pkl"
    normalization.write_bytes(b"normalisation statistics")
    (stage_dir / "stage_config.json").write_text(
        json.dumps(
            {
                **model_id.record(),
                "stage": stage,
                "name": "Balance",
                "description": "Stand",
                "reward_weights": {"forward_vel_weight": 0.0},
                "curriculum": dict(curriculum if curriculum is not None else RECORDED_CURRICULUM),
                "task_fingerprint": {"schema": "mesozoic.task-fingerprint/v2", "task_sha256": TASK},
                "run": {"seed": 42, "timesteps": 1_000},
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    if evidence:
        from environments.shared.reporting import save_evaluation_episodes

        protocol = {"evaluation_episodes": 3, "evaluation_seeds": [101], "seed_roles": {"publication_evaluation": 101}}
        (stage_dir.parent / "provenance.json").write_text(json.dumps(protocol), encoding="utf-8")
        save_evaluation_episodes(
            stage_dir,
            checkpoint_label="selected",
            task_sha256=TASK,
            evaluation_seed=101,
            checkpoint_path=checkpoint,
            normalization_path=normalization,
            rewards=[180.0, 220.0, 200.0],
            lengths=[1000] * 3,
            forward_velocities=[0.0] * 3,
            distances=[0.0] * 3,
            successes=[False] * 3,
        )
    return stage_dir


#: The trex hold block as it was declared on the day the certified run
#: ``20260810_145546`` trained: the rail sat at 1940.0 before commit
#: 8d26376 moved it to 2100.0 the same day.  Its kind is spelled by its
#: current name: the run recorded ``stance_quality/v1``, which decision
#: D-D82 renamed, so that record itself is refused, never judged
#: (``test_the_certified_run_s_own_record_is_refused_by_the_kind_rename``).
STANCE_CURRICULUM_AT_1940: dict[str, Any] = {
    "gate_kind": "hold_quality/v1",
    "gate_schema_version": 1,
    "timesteps": 11_000_000,
    "min_full_horizon_fraction": 0.95,
    "max_unsupported_duty": 0.02,
    "max_unsupported_duty_ucb": 0.02,
    "settle_steps": 200,
    "min_eval_episodes": 40,
    "min_avg_reward": 1940.0,
    "required_consecutive": 3,
}


def _stance_report(curriculum: dict[str, Any], *, mean_reward: float = 1950.0, thresholds: bool = True) -> dict:
    """A ``hold_gate_report.json`` as ``reporting.stance_report`` writes it: a PASS scored under *curriculum*."""
    report: dict[str, Any] = {
        "schema": "mesozoic.stance-gate-report/v2",
        "species": "tyrannosaurus_rex",
        "embodiment": "anatomical",
        "stage": 1,
        "gate_kind": "hold_quality/v1",
        "episodes": 40,
        "passed": True,
        "failures": [],
        "metrics": {
            "reward_mean": mean_reward,
            "full_horizon_fraction": 1.0,
            "mean_unsupported_duty": 0.001,
            "unsupported_duty_ucb": 0.002,
            "n_duty_episodes": 40,
        },
    }
    if thresholds:
        report["thresholds"] = {
            key: curriculum[key]
            for key in (
                "min_full_horizon_fraction",
                "max_unsupported_duty",
                "max_unsupported_duty_ucb",
                "min_avg_reward",
                "min_eval_episodes",
            )
        }
    return report


def _stance_stage_dir(tmp_path: Path, *, recorded: dict[str, Any], report: dict[str, Any]) -> Path:
    """A trex hold directory as the certified run left its ``01_stance`` (config, handoff pair, hold report), under
    the folder and kind names decision D-D82 gave them (:data:`STANCE_CURRICULUM_AT_1940`)."""
    stage_dir = tmp_path / "20260810_145546" / "01_hold"
    models = stage_dir / "models"
    models.mkdir(parents=True)
    (models / "robust_best_model.zip").write_bytes(b"policy weights")
    (models / "robust_best_model_vecnorm.pkl").write_bytes(b"normalisation statistics")
    (stage_dir / "stage_config.json").write_text(
        json.dumps(
            {
                "species": "tyrannosaurus_rex",
                "embodiment": "anatomical",
                "stage": 1,
                "name": "Balance",
                "description": "Stand",
                "reward_weights": {"forward_vel_weight": 0.0},
                "curriculum": dict(recorded),
                "task_fingerprint": {"schema": "mesozoic.task-fingerprint/v2", "task_sha256": TASK},
                "run": {"seed": 42, "timesteps": 11_000_000},
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    (stage_dir / "hold_gate_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return stage_dir


def _phase_a_verdict(stage_dir: Path) -> dict[str, Any]:
    """Backfill once, then strip the D-A22 fields: the file a pre-D-A22 backfill left behind."""
    backfill_gate_verdict(stage_dir)
    path = stage_dir / GATE_VERDICT_FILENAME
    phase_a = {
        k: v for k, v in json.loads(path.read_text(encoding="utf-8")).items() if k not in {"gate", "gate_sha256"}
    }
    path.write_text(json.dumps(phase_a, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return phase_a


class TestBackfill:
    @pytest.mark.parametrize("widened", [False, True])
    def test_backfill_can_publish_the_final_and_selected_panels(self, tmp_path, stable_provenance, widened):
        """Notebook publication consumes the saved verdict, including for a root with no training history."""
        import numpy as np

        from environments.shared.result_bundle import validate_result_bundle

        from .result_bundle_helpers import VELOCIRAPTOR_MONGOLIENSIS as model
        from .test_publish_cell import _initialize_run, _judged_run, _namespace, _publish, _run_dir

        run = _run_dir(tmp_path, model)
        _initialize_run(run, model)
        configs = _judged_run(run, model, (1,))
        stage = run / "stages" / "01_hold"
        config_path = stage / "config" / "stage_config.json"
        config = json.loads(config_path.read_text())
        config["curriculum"] = config.pop("curriculum_kwargs")
        config["run"]["timesteps"] = 100_000
        if widened:
            config["run"]["widened_from_run_id"] = "parent"
        else:
            training = stage / "training"
            training.mkdir(exist_ok=True)
            np.savez(training / "evaluations.npz", results=[[999.0]], ep_lengths=[[901]], timesteps=[100_000])
            (training / "metrics.json").write_text(json.dumps({"mean_forward_vel": 12, "mean_success_rate": 1}))
        config_path.write_text(json.dumps(config))

        backfill_gate_verdict(stage, force=True)
        _publish(_namespace(run, model, "hold", configs))
        assert validate_result_bundle(run)["status"] == "canonical-valid"
        result = json.loads((run / "publication" / "summary.json").read_text())["stages"]["1"]
        assert result["best_eval_reward"] == (None if widened else 999.0)
        assert result["selected_model_reward"] == 2.0
        assert result["final_eval_reward"] == 51.0
        assert result["avg_episode_length"] == 201.0
        assert result["avg_forward_vel"] == 0.25
        assert result["mean_success_rate"] == pytest.approx(1 / 3, abs=0.0001)

    @pytest.mark.parametrize("file", ["stage1_final.zip", "stage1_final_vecnorm.pkl"])
    def test_changed_final_pair_cannot_replace_a_verdict(self, tmp_path, file):
        from environments.shared.reporting import save_evaluation_episodes

        stage = _stage_dir(tmp_path)
        models = stage / "models"
        checkpoint = models / "stage1_final.zip"
        normalization = models / "stage1_final_vecnorm.pkl"
        checkpoint.write_bytes(b"final weights")
        normalization.write_bytes(b"final statistics")
        (stage / "metrics.json").write_text(json.dumps({"mean_success_rate": 1}))
        save_evaluation_episodes(
            stage,
            checkpoint_label="final",
            task_sha256=TASK,
            evaluation_seed=101,
            checkpoint_path=checkpoint,
            normalization_path=normalization,
            rewards=[1, 2, 3],
            lengths=[4, 5, 6],
            forward_velocities=[0] * 3,
            distances=[0] * 3,
            successes=[],
        )
        path = backfill_gate_verdict(stage)
        before = path.read_bytes()
        assert "mean_success_rate" not in json.loads(before)["stage_result"]
        (models / file).write_bytes(b"changed")
        with pytest.raises(BackfillError, match="not the certified final"):
            backfill_gate_verdict(stage, force=True)
        assert path.read_bytes() == before

    def test_absent_final_panel_does_not_inherit_training_metrics(self, tmp_path):
        import numpy as np

        stage = _stage_dir(tmp_path)
        np.savez(stage / "evaluations.npz", results=[[999.0]], ep_lengths=[[901]], timesteps=[1000])
        (stage / "metrics.json").write_text(json.dumps({"mean_forward_vel": 12, "mean_success_rate": 1}))
        backfill_gate_verdict(stage)
        result = read_gate_verdict(stage)["stage_result"]
        assert result["best_eval_reward"] == 999.0
        assert result["best_model_reward"] == 200.0
        assert not {"mean_reward", "mean_episode_length", "mean_forward_vel", "mean_success_rate"} & result.keys()

    def test_a_reward_gate_is_re_derived_from_hash_bound_evidence_and_records_the_recorded_gate(self, tmp_path, caplog):
        stage_dir = _stage_dir(tmp_path)
        with caplog.at_level(logging.INFO):
            written = backfill_gate_verdict(stage_dir)

        assert written == stage_dir / GATE_VERDICT_FILENAME
        verdict = read_gate_verdict(stage_dir)
        assert verdict is not None
        assert verdict["passed"] is True and verdict["failures"] == []
        assert (verdict["species"], verdict["embodiment"], verdict["stage"], verdict["stage_id"]) == (
            "dibothrosuchus_elaphros",
            "anatomical",
            1,
            "hold",
        )
        assert verdict["gate_kind"] == "reward_and_length/v1" and verdict["gate_schema_version"] == 1
        assert verdict["judged_by"] == BACKFILL_JUDGED_BY
        assert verdict["checkpoint"] == "models/best_model.zip"
        assert verdict["checkpoint_sha256"] == sha256_file(stage_dir / "models" / "best_model.zip")
        assert verdict["normalization_sha256"] == sha256_file(stage_dir / "models" / "best_model_vecnorm.pkl")
        assert verdict["task_sha256"] == TASK
        assert verdict["stage_result"]["best_model_reward"] == pytest.approx(200.0)
        assert verdict["stage_result"]["gate_passed"] is True
        # D-A22: the verdict digests what the directory actually ran under —
        # the recorded block's gate keys only (schedule and collapse excluded).
        assert verdict["gate"] == gate_config_view(RECORDED_CURRICULUM)
        assert verdict["gate"]["thresholds"] == {
            "min_avg_episode_length": 500,
            "min_avg_reward": 100,
            "required_consecutive": 3,
        }
        assert verdict["gate_sha256"] == gate_config_sha256(gate_config_view(RECORDED_CURRICULUM))
        assert "judged under the recorded gate configuration" in caplog.text

    def test_an_existing_verdict_is_never_overwritten_without_force(self, tmp_path):
        stage_dir = _stage_dir(tmp_path)
        phase_a = _phase_a_verdict(stage_dir)
        assert "gate_sha256" not in phase_a and read_gate_verdict(stage_dir) == phase_a

        with pytest.raises(BackfillError, match="already exists; pass --force"):
            backfill_gate_verdict(stage_dir)
        assert read_gate_verdict(stage_dir) == phase_a

    def test_force_re_derives_a_pre_d_a22_verdict_with_its_gate_digest(self, tmp_path):
        """The re-judge path for every pre-D-A22 directory: ``--force`` re-derives it, and the new
        file carries the gate it was judged under, which reuse rule 7 needs."""
        stage_dir = _stage_dir(tmp_path)
        phase_a = _phase_a_verdict(stage_dir)

        backfill_gate_verdict(stage_dir, force=True)

        verdict = read_gate_verdict(stage_dir)
        assert verdict is not None
        assert verdict["gate_sha256"] == gate_config_sha256(gate_config_view(RECORDED_CURRICULUM))
        assert verdict["gate"] == gate_config_view(RECORDED_CURRICULUM)
        assert {k: v for k, v in verdict.items() if k not in {"gate", "gate_sha256", "judged_at"}} == {
            k: v for k, v in phase_a.items() if k != "judged_at"
        }

    def test_gate_current_judges_and_digests_the_checkouts_block(self, tmp_path, caplog, legacy_checkout_gate):
        """Re-judging after a threshold edit records the stricter gate that the same evidence fails."""
        stage_dir = _stage_dir(tmp_path)
        current = legacy_checkout_gate
        assert current["gate_kind"] == "reward_and_length/v1"
        assert gate_config_sha256(gate_config_view(current)) != gate_config_sha256(
            gate_config_view(RECORDED_CURRICULUM)
        )

        with caplog.at_level(logging.INFO):
            backfill_gate_verdict(stage_dir, gate="current")

        verdict = read_gate_verdict(stage_dir)
        assert verdict is not None
        assert verdict["gate"] == gate_config_view(current)
        assert verdict["gate_sha256"] == gate_config_sha256(gate_config_view(current))
        assert verdict["passed"] is False
        assert any("best model reward 200.00 <" in failure for failure in verdict["failures"])
        assert "under the checkout's current dibothrosuchus_elaphros/anatomical 'hold' gate" in caplog.text
        # The recorded block on disk is untouched: only the verdict names the gate judged under.
        recorded = json.loads((stage_dir / "stage_config.json").read_text(encoding="utf-8"))["curriculum"]
        assert recorded == RECORDED_CURRICULUM
        # Judged under the recorded gate again, it passes and records that gate.
        backfill_gate_verdict(stage_dir, force=True, gate="recorded")
        verdict = read_gate_verdict(stage_dir)
        assert verdict is not None and verdict["passed"] is True
        assert verdict["gate_sha256"] == gate_config_sha256(gate_config_view(RECORDED_CURRICULUM))

    @pytest.mark.parametrize("model_id", (BRACHIOSAURUS_ALTITHORAX, DIBOTHROSUCHUS_ELAPHROS), ids=str)
    def test_gate_current_requires_a_heading_certificate_for_a_legacy_quadruped_hold(self, tmp_path, model_id):
        stage_dir = _stage_dir(tmp_path, model_id=model_id)
        backfill_gate_verdict(stage_dir, gate="recorded")
        recorded = read_gate_verdict(stage_dir)
        assert recorded["passed"] is True and recorded["gate_kind"] == "reward_and_length/v1"

        with pytest.raises(BackfillError, match=r"hold_heading_report\.json is missing"):
            backfill_gate_verdict(stage_dir, gate="current", force=True)
        assert read_gate_verdict(stage_dir) == recorded

    def test_an_unknown_gate_source_is_a_caller_error(self, tmp_path):
        stage_dir = _stage_dir(tmp_path)
        with pytest.raises(ValueError, match="gate must be one of"):
            backfill_gate_verdict(stage_dir, gate="edited")
        assert read_gate_verdict(stage_dir) is None

    def test_gate_current_fails_closed_when_the_checkout_has_no_gate_for_the_stage(self, tmp_path, monkeypatch):
        """No current block is a refusal, never a fallback to the recorded one."""
        from environments.shared import config as config_module

        stage_dir = _stage_dir(tmp_path)
        monkeypatch.setattr(config_module, "load_all_stages", lambda species: {2: {"curriculum_kwargs": {}}})
        with pytest.raises(BackfillError, match="declares no stage 1"):
            backfill_gate_verdict(stage_dir, gate="current")
        monkeypatch.setattr(config_module, "load_all_stages", lambda species: {1: {"curriculum_kwargs": {}}})
        with pytest.raises(BackfillError, match="declares no \\[curriculum\\] block"):
            backfill_gate_verdict(stage_dir, gate="current")

        def broken(species):
            raise RuntimeError("no such species config")

        monkeypatch.setattr(config_module, "load_all_stages", broken)
        with pytest.raises(BackfillError, match="cannot be loaded: no such species config"):
            backfill_gate_verdict(stage_dir, gate="current")
        assert read_gate_verdict(stage_dir) is None

    def test_a_retired_task_success_gate_is_refused_even_with_hash_bound_evidence(self, tmp_path):
        """task_success/v1 left with the hunt nodes (decision D-D59): refused naming it, never written as a FAIL."""
        from environments.shared.reporting import save_evaluation_episodes

        stage_dir = _stage_dir(tmp_path, curriculum=TASK_SUCCESS_CURRICULUM, evidence=False)
        models = stage_dir / "models"
        save_evaluation_episodes(
            stage_dir,
            rewards=[600.0] * 30,
            lengths=[1000] * 30,
            forward_velocities=[1.0] * 30,
            distances=[5.0] * 30,
            successes=[True] * 20 + [False] * 10,
            evaluation_seed=3042,
            checkpoint_label="selected",
            task_sha256=TASK,
            checkpoint_path=models / "best_model.zip",
            normalization_path=models / "best_model_vecnorm.pkl",
        )

        with pytest.raises(
            BackfillError,
            match=r"the recorded 'hold' block cannot be judged: gate_kind 'task_success/v1' was removed with the "
            r"hunt nodes \(decision D-D59\)",
        ):
            backfill_gate_verdict(stage_dir)
        assert read_gate_verdict(stage_dir) is None

    def test_a_retired_success_floor_is_refused(self, tmp_path):
        stage_dir = _stage_dir(tmp_path, curriculum=dict(RECORDED_CURRICULUM, min_success_rate=0.5))
        with pytest.raises(
            BackfillError, match=r"'min_success_rate' was removed with the hunt nodes \(decision D-D59\)"
        ):
            backfill_gate_verdict(stage_dir)
        assert read_gate_verdict(stage_dir) is None

    def test_a_recovery_gate_is_refused(self, tmp_path):
        stage_dir = _stage_dir(
            tmp_path,
            curriculum={
                "gate_kind": "recover_quality/v1",
                "gate_schema_version": 1,
                "min_recovery_success_lcb": 0.3,
                "recovery_t_recover_steps": 100,
                "recovery_dwell_steps": 50,
            },
            model_id=ModelId("tyrannosaurus_rex", "anatomical"),
            stage="recover",
        )
        with pytest.raises(BackfillError, match="requires a fresh policy panel"):
            backfill_gate_verdict(stage_dir)
        assert read_gate_verdict(stage_dir) is None

    @pytest.mark.parametrize(
        ("field", "message"),
        [
            ("embodiment", "does not name its model"),
            ("stage", "no usable stage"),
            ("task_fingerprint", "records no task fingerprint"),
        ],
    )
    def test_missing_identity_cannot_be_supplied_at_judgement(self, tmp_path, field, message):
        stage_dir = _stage_dir(tmp_path)
        config = stage_dir / "stage_config.json"
        record = json.loads(config.read_text(encoding="utf-8"))
        del record[field]
        config.write_text(json.dumps(record), encoding="utf-8")
        with pytest.raises(BackfillError, match=message):
            backfill_gate_verdict(stage_dir)
        assert read_gate_verdict(stage_dir) is None

    @pytest.mark.parametrize(
        ("field", "value", "message"),
        [
            ("task_sha256", "", "records no task_sha256"),
            ("task_sha256", "sha256:" + "d" * 64, "not the task the stage ran"),
            ("normalization_sha256", "", "records no normalization_sha256"),
            ("normalization_sha256", "sha256:" + "d" * 64, "not the certified selected statistics"),
            ("checkpoint", "final", "wrong checkpoint label"),
            ("evaluation_seed", "987", "not recorded in provenance"),
            ("reward", "nan", "non-finite"),
            ("length", "0", "must be positive"),
        ],
    )
    def test_invalid_episode_evidence_leaves_the_previous_verdict_untouched(self, tmp_path, field, value, message):
        from .result_bundle_helpers import _rewrite_csv_column

        stage_dir = _stage_dir(tmp_path)
        path = backfill_gate_verdict(stage_dir)
        before = path.read_bytes()
        _rewrite_csv_column(stage_dir / SELECTED_EVIDENCE_CSV, field=field, value=value)
        with pytest.raises(BackfillError, match=message):
            backfill_gate_verdict(stage_dir, force=True)
        assert path.read_bytes() == before

    def test_evidence_without_a_task_success_column_records_no_success_rate(self, tmp_path):
        """A model with no success keys writes no task_success column (decision D-D59's amendment); the verdict then
        records no best_model_success_rate rather than a zero."""
        stage_dir = _stage_dir(tmp_path)
        path = stage_dir / SELECTED_EVIDENCE_CSV
        with path.open(newline="", encoding="utf-8") as source:
            reader = csv.DictReader(source)
            rows = list(reader)
            fieldnames = [name for name in reader.fieldnames or [] if name != "task_success"]
        with path.open("w", newline="", encoding="utf-8") as destination:
            writer = csv.DictWriter(destination, fieldnames=fieldnames, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)
        backfill_gate_verdict(stage_dir)
        verdict = read_gate_verdict(stage_dir)
        assert verdict is not None and verdict["passed"] is True
        assert verdict["stage_result"]["best_model_reward"] == pytest.approx(200.0)
        assert "best_model_success_rate" not in verdict["stage_result"]

    def test_missing_evidence_is_refused(self, tmp_path):
        stage_dir = _stage_dir(tmp_path, evidence=False)
        import numpy as np

        np.savez(stage_dir / "evaluations.npz", results=[[200.0]], ep_lengths=[[1000]], timesteps=[1000])
        with pytest.raises(BackfillError, match="missing evaluation_selected.csv"):
            backfill_gate_verdict(stage_dir)
        assert read_gate_verdict(stage_dir) is None

    def test_evidence_bound_to_another_checkpoint_is_refused(self, tmp_path):
        stage_dir = _stage_dir(tmp_path)
        (stage_dir / "models" / "best_model.zip").write_bytes(b"rewritten after the evidence")
        with pytest.raises(BackfillError, match="not the certified selected checkpoint"):
            backfill_gate_verdict(stage_dir)
        assert read_gate_verdict(stage_dir) is None

    def test_a_missing_curriculum_block_is_refused(self, tmp_path):
        stage_dir = _stage_dir(tmp_path)
        config_path = stage_dir / "stage_config.json"
        record = json.loads(config_path.read_text(encoding="utf-8"))
        del record["curriculum"]
        config_path.write_text(json.dumps(record), encoding="utf-8")
        with pytest.raises(BackfillError, match="records no curriculum block"):
            backfill_gate_verdict(stage_dir)
        record["curriculum_kwargs"] = RECORDED_CURRICULUM
        config_path.write_text(json.dumps(record), encoding="utf-8")
        with pytest.raises(BackfillError, match="records no curriculum block"):
            backfill_gate_verdict(stage_dir)
        assert read_gate_verdict(stage_dir) is None


class TestStanceReports:
    """A report must identify the checkpoint and normalization used to score it."""

    @pytest.mark.parametrize(
        "model_id",
        (ModelId("allosaurus_fragilis", "anatomical"), ModelId("compsognathus_longipes", "robot")),
        ids=str,
    )
    def test_a_recorded_touch_pass_cannot_replace_a_six_heading_certificate(self, tmp_path, model_id):
        from .stance_v1_helpers import legacy_hold_curriculum

        legacy = legacy_hold_curriculum(model_id)
        stage_dir = _stage_dir(tmp_path, model_id=model_id, curriculum=legacy, evidence=False)
        report = {**_stance_report(legacy), **model_id.record()}
        (stage_dir / "hold_gate_report.json").write_text(json.dumps(report), encoding="utf-8")
        with pytest.raises(BackfillError, match="cannot bind"):
            backfill_gate_verdict(stage_dir, gate="recorded")
        with pytest.raises(BackfillError, match=r"hold_heading_report\.json is missing"):
            backfill_gate_verdict(stage_dir, gate="current", force=True)
        assert read_gate_verdict(stage_dir) is None

    def test_the_certified_run_s_own_record_is_refused_by_the_kind_rename(self, tmp_path):
        """The run recorded ``stance_quality/v1`` in ``01_stance``; decision D-D82 renamed the kind to
        ``hold_quality/v1`` and no reader accepts both names, so that record is refused naming the rename,
        never judged, and nothing is written."""
        recorded = {**STANCE_CURRICULUM_AT_1940, "gate_kind": "stance_quality/v1"}
        report = {**_stance_report(recorded), "gate_kind": "stance_quality/v1"}
        stage_dir = _stance_stage_dir(tmp_path, recorded=recorded, report=report)
        stage_dir = stage_dir.rename(stage_dir.with_name("01_stance"))
        with pytest.raises(BackfillError) as excinfo:
            backfill_gate_verdict(stage_dir)
        assert str(excinfo.value) == (
            "the recorded 'hold' block cannot be judged: gate_kind 'stance_quality/v1' was renamed to "
            "'hold_quality/v1' (decision D-D82); use 'hold_quality/v1' (no reader accepts both names, so a frozen "
            "record declaring the old one cannot be re-judged: retrain the stage)"
        )
        assert read_gate_verdict(stage_dir) is None

    def test_gate_current_refuses_a_report_scored_under_another_gate(self, tmp_path):
        """The one real-world use of ``--gate current`` on a hold directory: refused, never a false
        certificate under the moved gate.  The trex hold stage now declares the six-heading certificate
        ``hold_quality_heading/v1`` (D-D32; ``hold_quality/v2`` from D-D24), whose arm admits only a
        ``hold_heading_report.json`` the heading code scored on this handoff pair; the directory holds
        none, and a v1 report scored under the 1940 rail (whose 1950 would also fail the current 2600
        rail) is not one under any name."""
        current = load_all_stages(ModelId("tyrannosaurus_rex", "anatomical"))[1]["curriculum_kwargs"]
        assert current["gate_kind"] == "hold_quality_heading/v1" and current["min_avg_reward"] == 2600.0
        stage_dir = _stance_stage_dir(
            tmp_path, recorded=STANCE_CURRICULUM_AT_1940, report=_stance_report(STANCE_CURRICULUM_AT_1940)
        )
        with pytest.raises(BackfillError, match=r"hold_heading_report\.json is missing"):
            backfill_gate_verdict(stage_dir, gate="current", force=True)
        assert read_gate_verdict(stage_dir) is None
        # Renamed into the certificate's place, the v1 report is still refused by name.
        (stage_dir / "hold_heading_report.json").write_text(
            (stage_dir / "hold_gate_report.json").read_text(encoding="utf-8"), encoding="utf-8"
        )
        with pytest.raises(BackfillError) as excinfo:
            backfill_gate_verdict(stage_dir, gate="current", force=True)
        message = str(excinfo.value)
        assert "cannot back a hold_quality_heading/v1 verdict under the current 'hold' block" in message
        # The certificate schema was re-pinned from /v1 to /v2 (decision D-D33); /v3 since decision D-D82 renamed the
        # family (R3).
        assert "not 'mesozoic.hold-heading-report/v3'" in message
        assert "notebook JUDGE branch" in message
        assert read_gate_verdict(stage_dir) is None
        (stage_dir / "hold_heading_report.json").unlink()
        with pytest.raises(BackfillError, match="cannot bind"):
            backfill_gate_verdict(stage_dir, gate="recorded")
        # And under the current gate once a certificate scored under it is on disk:
        # the synthetic grid re-derives, so its verdict is written -- the FAIL it
        # re-derives to, since its statue-like episodes score 1000 at every heading
        # against the 2600 rail, which still applies at each.
        from environments.shared.reporting.stance_report import write_stance_heading_report

        from .stance_heading_helpers import heading_report
        from .stance_v2_helpers import stage_record

        heading_dir = tmp_path / "20261010_120000" / "01_hold"
        stage_record(heading_dir, current)
        write_stance_heading_report(heading_dir, heading_report(heading_dir, current))
        backfill_gate_verdict(heading_dir, gate="current")
        verdict = read_gate_verdict(heading_dir)
        assert verdict["gate_sha256"] == gate_config_sha256(gate_config_view(current))
        assert verdict["passed"] is False and verdict["stage_result"]["stance_heading_clean_seeds"] == 40
        assert len(verdict["failures"]) == 6
        assert all("mean_reward 1000.0 < 2600.0 (rail)" in failure for failure in verdict["failures"])

    def test_gate_current_on_a_v2_stance_refuses_another_gate_and_re_derives_its_own(self, tmp_path, monkeypatch):
        """``--gate current`` on a hold stage whose current gate is ``hold_quality/v2``: a v2 report scored under an
        older rail is refused, never re-scored; one the v2 code scored under the current block re-derives, so its
        verdict is written -- the FAIL it re-derives to, since its statue-like episodes score 1000 against the rail.

        No committed hold stage declares v2 since the velociraptor's moved to the six-heading certificate
        (2026-11-06, as the T-Rex's and the anatomical compsognathus's did with D-D32), so the checkout's current
        block is the velociraptor's own v2 block under the v2 kind, served the way the checkout would serve it."""
        from environments.shared import config as config_module
        from environments.shared.reporting.stance_report import write_stance_gate_report

        from .stance_v2_helpers import stage_record, v2_report

        model_id = ModelId("velociraptor_mongoliensis", "anatomical")
        stages = load_all_stages(model_id)
        current = {**stages[1]["curriculum_kwargs"], "gate_kind": "hold_quality/v2"}
        rail = current["min_avg_reward"]
        assert rail == 2240.0  # 0.60 x the physics-r7 statue (3732.8); 1950 on r6, 2000 on r5
        served = {**stages, 1: {**stages[1], "curriculum_kwargs": current}}
        monkeypatch.setattr(config_module, "load_all_stages", lambda species: served)
        older = {**current, "min_avg_reward": 900.0}
        stale_dir = tmp_path / "20261009_120000" / "01_hold"
        stage_record(stale_dir, older, model_id=model_id)
        write_stance_gate_report(stale_dir, v2_report(stale_dir, older, model_id=model_id))
        with pytest.raises(BackfillError) as excinfo:
            backfill_gate_verdict(stale_dir, gate="current", force=True)
        message = str(excinfo.value)
        assert "cannot back a hold_quality/v2 verdict under the current 'hold' block" in message
        assert f"min_avg_reward: judged at 900.0, configured {rail} now" in message
        assert "notebook JUDGE branch" in message
        assert read_gate_verdict(stale_dir) is None
        # The same evidence still backfills under the gate it was scored under.
        backfill_gate_verdict(stale_dir, gate="recorded")
        assert read_gate_verdict(stale_dir)["gate_sha256"] == gate_config_sha256(gate_config_view(older))

        v2_dir = tmp_path / "20261010_120000" / "01_hold"
        stage_record(v2_dir, current, model_id=model_id)
        write_stance_gate_report(v2_dir, v2_report(v2_dir, current, model_id=model_id))
        backfill_gate_verdict(v2_dir, gate="current")
        verdict = read_gate_verdict(v2_dir)
        assert verdict["gate_sha256"] == gate_config_sha256(gate_config_view(current))
        assert verdict["passed"] is False and verdict["stage_result"]["stance_clean_count"] == 40
        assert verdict["failures"] == [f"stage 1 mean_reward 1000.0 < {rail} (rail)"]


class TestCommandLine:
    def test_the_default_judges_under_the_recorded_gate(self, tmp_path, capsys):
        stage_dir = _stage_dir(tmp_path)
        assert main([str(stage_dir)]) == 0
        assert capsys.readouterr().out.strip() == str(stage_dir / GATE_VERDICT_FILENAME)
        assert read_gate_verdict(stage_dir)["gate_sha256"] == gate_config_sha256(gate_config_view(RECORDED_CURRICULUM))

    def test_force_and_gate_current_are_forwarded(self, tmp_path, legacy_checkout_gate):
        stage_dir = _stage_dir(tmp_path)
        _phase_a_verdict(stage_dir)
        assert main([str(stage_dir)]) == 1
        assert "gate_sha256" not in read_gate_verdict(stage_dir)
        assert main([str(stage_dir), "--force", "--gate", "current"]) == 0
        assert read_gate_verdict(stage_dir)["gate_sha256"] == gate_config_sha256(gate_config_view(legacy_checkout_gate))

    def test_an_unknown_gate_source_is_rejected_by_the_parser(self, tmp_path):
        stage_dir = _stage_dir(tmp_path)
        with pytest.raises(SystemExit):
            main([str(stage_dir), "--gate", "edited"])
        assert read_gate_verdict(stage_dir) is None

    @pytest.mark.parametrize("flag", ["--stage", "--species", "--embodiment"])
    def test_command_line_cannot_replace_recorded_identity(self, tmp_path, flag):
        stage_dir = _stage_dir(tmp_path)
        with pytest.raises(SystemExit):
            main([str(stage_dir), flag, "other"])
        assert read_gate_verdict(stage_dir) is None


class TestStanceV2Reports:
    """``hold_quality/v2`` (decision D-D23): admitted on the judge's own check, or refused -- never a FAIL written.

    The v2 report records which code scored it, the full gate view, the
    measurement manifest and the handoff digests, so unlike v1 the tool can
    prove the report describes this gate and this checkpoint; one that does
    not is a refusal naming why, leaving the directory without a verdict
    (absence never reads as a pass, and a FAIL would read as "judged").
    """

    @staticmethod
    def _stage(
        tmp_path: Path, *, recorded: dict[str, Any] | None = None, run: str = "20261010_120000", **report_kwargs: Any
    ) -> Path:
        from environments.shared.reporting.stance_report import write_stance_gate_report

        from .stance_v2_helpers import stage_record, v2_report

        stage_dir = tmp_path / run / "01_hold"
        stage_dir.mkdir(parents=True)
        # The record the stage ran under (its block may differ from the one
        # the report scored), written first so v2_report keeps it.
        stage_record(stage_dir, recorded)
        report = v2_report(stage_dir, **report_kwargs)
        write_stance_gate_report(stage_dir, report)
        return stage_dir

    def test_an_admissible_report_is_re_derived_into_a_verdict_with_its_numbers(self, tmp_path):
        stage_dir = self._stage(tmp_path)
        backfill_gate_verdict(stage_dir)
        verdict = read_gate_verdict(stage_dir)
        assert verdict is not None
        assert verdict["passed"] is True and verdict["failures"] == []
        assert verdict["gate_kind"] == "hold_quality/v2" and verdict["judged_by"] == BACKFILL_JUDGED_BY
        assert verdict["stage_result"]["stance_clean_count"] == 40
        assert verdict["stage_result"]["stance_n_episodes"] == 40
        assert verdict["stage_result"]["stance_clean_fraction"] == 1.0  # what the catalog headlines beside the bound
        assert verdict["stage_result"]["stance_clean_lcb"] == pytest.approx(0.9278, abs=1e-4)
        assert verdict["stage_result"]["stance_statue_mean_reward"] == pytest.approx(1000.0)

    def test_a_tampered_v2_summary_block_is_overwritten_by_rederived_statistics(self, tmp_path):
        """Regression (B5): tampered summary numbers in hold_gate_report.json must be replaced by re-derived stats."""
        stage_dir = self._stage(tmp_path, n_clean=39, defect={"settle_airborne_substeps": 4.0})
        path = stage_dir / "hold_gate_report.json"
        report = json.loads(path.read_text(encoding="utf-8"))
        honest_lcb = report["result"]["clean_lcb"]
        report["result"]["clean_lcb"] = 0.9999
        report["result"]["clean_fraction"] = 1.0
        report["statue"]["mean_reward"] = 99999.0
        path.write_text(json.dumps(report), encoding="utf-8")

        backfill_gate_verdict(stage_dir)
        verdict = read_gate_verdict(stage_dir)
        assert verdict is not None and verdict["passed"] is True
        assert verdict["stage_result"]["stance_clean_count"] == 39
        assert verdict["stage_result"]["stance_clean_fraction"] == pytest.approx(39 / 40)
        assert verdict["stage_result"]["stance_clean_lcb"] == pytest.approx(honest_lcb)
        assert verdict["stage_result"]["stance_statue_mean_reward"] == pytest.approx(1000.0)

    def test_a_report_rolled_before_a_later_metric_keeps_its_verdict_or_is_refused_by_name(self, tmp_path):
        """Its rows lack the pad's fore-aft CoP (D-D28): the same verdict where no criterion reads it, a refusal
        -- never a FAIL, which every later --trunk-from would read as judged -- where one does."""
        from environments.shared.gait.stance_metrics import STANCE_METRIC_LATER_FIELDS

        from .stance_v2_helpers import V2_CURRICULUM

        def drop_later(stage_dir: Path) -> None:
            path = stage_dir / "hold_gate_report.json"
            report = json.loads(path.read_text(encoding="utf-8"))
            for rows in (report["episode_evidence"], report["statue"]["episode_evidence"]):
                for row in rows:
                    for name in STANCE_METRIC_LATER_FIELDS:
                        del row[name]
            path.write_text(json.dumps(report), encoding="utf-8")

        today, earlier = self._stage(tmp_path, run="20261010_120000"), self._stage(tmp_path, run="20261010_130000")
        drop_later(earlier)
        backfill_gate_verdict(today)
        backfill_gate_verdict(earlier)

        def judged(stage_dir: Path) -> dict[str, Any]:
            verdict = read_gate_verdict(stage_dir)
            assert verdict is not None
            result = {key: value for key, value in verdict["stage_result"].items() if not key.endswith("_path")}
            return {"passed": verdict["passed"], "failures": verdict["failures"], "gate": verdict["gate_sha256"],
                    "stage_result": result}  # fmt: skip

        assert judged(earlier) == judged(today) and judged(today)["passed"] is True
        declaring = {**V2_CURRICULUM, "max_sole_cop_fore_aft": 0.8}
        stage_dir = self._stage(tmp_path, run="20261010_140000", recorded=declaring, curriculum=declaring)
        drop_later(stage_dir)
        with pytest.raises(BackfillError, match="record no metric for the declared max_sole_cop_fore_aft"):
            backfill_gate_verdict(stage_dir)
        assert not (stage_dir / GATE_VERDICT_FILENAME).exists()

    def test_a_failing_report_is_written_as_the_fail_it_re_derives_to(self, tmp_path):
        stage_dir = self._stage(tmp_path, n_clean=36, defect={"settle_airborne_substeps": 4.0})
        backfill_gate_verdict(stage_dir)
        verdict = read_gate_verdict(stage_dir)
        assert verdict is not None and verdict["passed"] is False
        assert any("36/40 episodes clean" in failure for failure in verdict["failures"])

    def test_a_missing_report_is_refused_and_writes_nothing(self, tmp_path):
        stage_dir = self._stage(tmp_path)
        (stage_dir / "hold_gate_report.json").unlink()
        with pytest.raises(BackfillError, match="hold_gate_report.json is missing"):
            backfill_gate_verdict(stage_dir)
        assert not (stage_dir / GATE_VERDICT_FILENAME).exists()

    def test_a_report_scored_under_other_thresholds_is_refused(self, tmp_path):
        from .stance_v2_helpers import V2_CURRICULUM

        stage_dir = self._stage(tmp_path, recorded={**V2_CURRICULUM, "settle_steps": 150})
        with pytest.raises(BackfillError, match=r"scored under other thresholds.*settle_steps"):
            backfill_gate_verdict(stage_dir)
        assert not (stage_dir / GATE_VERDICT_FILENAME).exists()

    def test_a_report_for_another_checkpoint_is_refused(self, tmp_path):
        stage_dir = self._stage(tmp_path)
        (stage_dir / "models" / "robust_best_model.zip").write_bytes(b"retrained weights")
        with pytest.raises(BackfillError, match="not the handoff robust_best_model's"):
            backfill_gate_verdict(stage_dir)
        assert not (stage_dir / GATE_VERDICT_FILENAME).exists()

    def test_a_v1_scored_report_in_a_v2_directory_is_refused(self, tmp_path):
        stage_dir = self._stage(tmp_path)
        path = stage_dir / "hold_gate_report.json"
        report = json.loads(path.read_text(encoding="utf-8"))
        report["scored_gate_kind"] = "hold_quality/v1"
        path.write_text(json.dumps(report), encoding="utf-8")
        with pytest.raises(BackfillError, match="was scored by 'hold_quality/v1'"):
            backfill_gate_verdict(stage_dir)

    @pytest.mark.parametrize(
        ("edit", "message"),
        [
            (
                lambda r: [row.update(seed=5000 + i) for i, row in enumerate(r["episode_evidence"])],
                "not the certification panel seed 3042",
            ),
            (lambda r: r.update(statue=None), "rolled no statue panel"),
            (lambda r: r.update(episode_evidence=[]), "records no episode rows"),
            (
                lambda r: r["episode_evidence"][0].update(settle_airborne_substeps=4.0),
                "disagrees with the one re-derived",
            ),
            (lambda r: r.update(task_sha256="sha256:" + "0" * 64), "but the stage ran task"),
        ],
        ids=["off-panel-seeds", "no-statue-rows", "no-rows", "row-edited", "other-task"],
    )
    def test_a_report_that_cannot_be_re_derived_is_refused_never_written_as_a_fail(self, tmp_path, edit, message):
        """The judge's re-derivation is part of its admission check, so backfill refuses on it too.

        Each of these used to be written as ``passed = False`` -- a FAIL that
        reads as "judged and failed" to every later ``--trunk-from`` and needs
        ``--force`` to undo -- although no panel was ever judged.  Only a
        panel that re-derives cleanly to a failing verdict is a FAIL
        (``test_a_failing_report_is_written_as_the_fail_it_re_derives_to``).
        """
        stage_dir = self._stage(tmp_path)
        path = stage_dir / "hold_gate_report.json"
        report = json.loads(path.read_text(encoding="utf-8"))
        edit(report)
        path.write_text(json.dumps(report), encoding="utf-8")
        with pytest.raises(BackfillError, match=message):
            backfill_gate_verdict(stage_dir)
        assert not (stage_dir / GATE_VERDICT_FILENAME).exists()


class TestStanceHeadingCertificates:
    """The six-heading certificate (decision D-D32): backfilled from its own report or refused -- never a FAIL
    written for want of it, and never from the yaw-zero v2 report beside it."""

    @staticmethod
    def _stage(tmp_path: Path, *, run: str = "20261012_120000", **report_kwargs: Any) -> Path:
        from environments.shared.reporting.stance_report import write_stance_heading_report

        from .stance_heading_helpers import HEADING_CURRICULUM, heading_report
        from .stance_v2_helpers import stage_record

        stage_dir = tmp_path / run / "01_hold"
        stage_dir.mkdir(parents=True)
        stage_record(stage_dir, HEADING_CURRICULUM)
        write_stance_heading_report(stage_dir, heading_report(stage_dir, **report_kwargs))
        return stage_dir

    def test_a_heading_directory_is_backfilled_from_its_certificate(self, tmp_path):
        from .stance_heading_helpers import HEADING_CURRICULUM

        stage_dir = self._stage(tmp_path)
        backfill_gate_verdict(stage_dir)
        verdict = read_gate_verdict(stage_dir)
        assert verdict is not None and verdict["passed"] is True and verdict["judged_by"] == BACKFILL_JUDGED_BY
        assert verdict["gate_kind"] == "hold_quality_heading/v1"
        assert verdict["gate_sha256"] == gate_config_sha256(gate_config_view(HEADING_CURRICULUM))
        assert verdict["stage_result"]["stance_heading_clean_seeds"] == 40
        assert verdict["stage_result"]["stance_heading_n_seeds"] == 40
        assert verdict["stage_result"]["stance_heading_clean_seed_lcb"] == pytest.approx(0.9278, abs=1e-4)

    def test_the_numbers_written_are_the_re_derived_ones(self, tmp_path):
        """A bound edited in the certificate's result block (which the judge does not cross-check) is not copied."""
        from .stance_heading_helpers import FALL

        stage_dir = self._stage(tmp_path, defects={(index, 90.0): FALL for index in range(2)})
        path = stage_dir / "hold_heading_report.json"
        certificate = json.loads(path.read_text(encoding="utf-8"))
        honest = dict(certificate["result"])
        certificate["result"].update(n_seeds=400, clean_seed_fraction=1.0, clean_seed_lcb=0.99)
        path.write_text(json.dumps(certificate), encoding="utf-8")
        backfill_gate_verdict(stage_dir)
        verdict = read_gate_verdict(stage_dir)
        assert verdict is not None and verdict["passed"] is True
        assert verdict["stage_result"]["stance_heading_n_seeds"] == 40
        assert verdict["stage_result"]["stance_heading_clean_seeds"] == 38
        assert verdict["stage_result"]["stance_heading_clean_seed_fraction"] == 38 / 40
        assert verdict["stage_result"]["stance_heading_clean_seed_lcb"] == honest["clean_seed_lcb"] < 0.9

    def test_a_failing_certificate_is_written_as_the_fail_it_re_derives_to(self, tmp_path):
        from .stance_heading_helpers import SEED_52_FALLS

        stage_dir = self._stage(tmp_path, defects=SEED_52_FALLS)
        backfill_gate_verdict(stage_dir)
        verdict = read_gate_verdict(stage_dir)
        assert verdict is not None and verdict["passed"] is False
        assert any("heading -90" in failure for failure in verdict["failures"])

    def test_a_heading_directory_with_only_a_v2_report_is_refused(self, tmp_path):
        from environments.shared.reporting.stance_report import write_stance_gate_report

        from .stance_v2_helpers import V2_CURRICULUM, v2_report

        stage_dir = self._stage(tmp_path)
        (stage_dir / "hold_heading_report.json").unlink()
        write_stance_gate_report(stage_dir, v2_report(stage_dir, V2_CURRICULUM))
        with pytest.raises(BackfillError, match=r"hold_heading_report\.json is missing"):
            backfill_gate_verdict(stage_dir)
        assert not (stage_dir / GATE_VERDICT_FILENAME).exists()

    def test_an_inadmissible_certificate_is_refused_and_writes_nothing(self, tmp_path):
        stage_dir = self._stage(tmp_path)
        (stage_dir / "models" / "robust_best_model.zip").write_bytes(b"retrained after judging")
        with pytest.raises(BackfillError) as excinfo:
            backfill_gate_verdict(stage_dir)
        assert "cannot back a hold_quality_heading/v1 verdict" in str(excinfo.value)
        assert "not the handoff robust_best_model's" in str(excinfo.value)
        assert not (stage_dir / GATE_VERDICT_FILENAME).exists()

    def test_a_hand_edited_cell_is_refused_not_raised(self, tmp_path):
        stage_dir = self._stage(tmp_path)
        path = stage_dir / "hold_heading_report.json"
        certificate = json.loads(path.read_text(encoding="utf-8"))
        certificate["headings"][0]["episode_evidence"] = 1
        path.write_text(json.dumps(certificate), encoding="utf-8")
        with pytest.raises(BackfillError, match="certificate cannot be re-derived"):
            backfill_gate_verdict(stage_dir, force=True)
        assert not (stage_dir / GATE_VERDICT_FILENAME).exists()
