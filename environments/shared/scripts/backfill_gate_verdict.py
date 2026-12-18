"""Re-derive gate_verdict.json from a stage's recorded model, task and evidence.

Run with python -m environments.shared.scripts.backfill_gate_verdict <stage_dir>
[--force] [--gate recorded|current]. The default gate comes from the
stage's training record. Use --gate current to test the checkout's gate.

Hold v2, heading and command-tracking panels must pass the same admission
checks as a fresh judgement. Reward gates require the selected evaluation
CSV bound to the recorded protocol and both handoff files. When present,
the final evaluation CSV must match the final pair. A v1 hold report
lacks that binding and recovery needs a fresh panel. Re-evaluate those
stages with the notebook. --force can replace an existing verdict only in
an unsealed run.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any, Mapping

from environments.shared.model_id import ModelId
from environments.shared.run_layout import SELECTED_EVIDENCE_CSV as SELECTED_EVIDENCE_CSV
from environments.shared.run_layout import STAGE_CONFIG_FILENAME, RunLayout, StageLayout

logger = logging.getLogger(__name__)

BACKFILL_JUDGED_BY = "backfill"

#: Which ``[curriculum]`` block the verdict is judged under and digests
#: (D-A22): the one the directory's ``stage_config.json`` recorded, or the
#: checkout's current one for the stage.
GATE_SOURCES = ("recorded", "current")


class BackfillError(RuntimeError):
    """The stage directory lacks the evidence a verdict could be re-derived from."""


def _load_json(path: Path, *, what: str) -> Any:
    if not path.is_file():
        raise BackfillError(f"{what} is missing: {path}")
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise BackfillError(f"{what} is unreadable: {path}: {exc}") from exc


def backfill_gate_verdict(
    stage_dir: "str | Path",
    *,
    force: bool = False,
    gate: str = "recorded",
) -> Path:
    """Re-derive and write *stage_dir*'s ``gate_verdict.json`` from its evidence.

    The model and stage always come from stage_config.json. No verdict is
    written for missing or inconsistent evidence, or into a complete bundle.
    """
    from environments.shared.curriculum.checkpoints import select_handoff_checkpoint
    from environments.shared.curriculum.command_tracking_evidence import COMMAND_TRACKING_REPORT_JSON
    from environments.shared.curriculum.command_tracking_gate import COMMAND_TRACKING_GATE_KIND, CommandTrackingResult
    from environments.shared.curriculum.gate_schema import (
        RENAMED_ARTIFACT_NAMES,
        gate_config_view,
        renamed_record_notes,
        retired_gate_declarations,
    )
    from environments.shared.curriculum.recovery_gate import RECOVERY_GATE_KIND
    from environments.shared.curriculum.stance_gate import STANCE_GATE_KIND
    from environments.shared.curriculum.stance_gate_v2 import STANCE_GATE_V2_KIND, StanceV2Result
    from environments.shared.curriculum.stance_heading_gate import (
        STANCE_HEADING_GATE_KIND,
        STANCE_HEADING_REPORT_JSON,
        StanceHeadingResult,
    )
    from environments.shared.reporting import build_stage_results_from_eval_data, evaluate_stage_gate
    from environments.shared.reporting.command_tracking_report import command_tracking_stage_result
    from environments.shared.reporting.gates import (
        _admit_command_tracking_report,
        _admit_stance_heading_report,
        _admit_stance_v2_report,
        _current_task_sha256,
    )
    from environments.shared.reporting.stage_artifacts import stance_heading_stage_result, stance_v2_stage_result
    from environments.shared.result_bundle import (
        GATE_VERDICT_FILENAME,
        ResultBundleError,
        read_bundle_status,
        write_gate_verdict,
    )
    from environments.shared.result_bundle.evidence import backfill_evaluation_metrics, evaluation_task_sha256
    from environments.shared.result_metrics import FINAL_METRICS, SELECTED_METRICS
    from environments.shared.stage_manifest import StageManifestError, load_stage_manifest

    if gate not in GATE_SOURCES:
        raise ValueError(f"gate must be one of {GATE_SOURCES}, not {gate!r}")
    stage_path = Path(stage_dir)
    if not stage_path.is_dir():
        raise BackfillError(f"{stage_path} is not a stage directory")
    # A complete bundle is immutable: a verdict added or rewritten in one of its stage directories stops its
    # manifest verifying. Refused before anything is read or written, and --force does not lift it.
    run_path = RunLayout.for_stage(stage_path.resolve()).run_dir
    try:
        bundle_status = read_bundle_status(run_path)
    except ResultBundleError as exc:
        raise BackfillError(
            f"the bundle status of run {run_path} is unknown, so it cannot be written to: {exc}. Restore a "
            "readable artifact_manifest.json there (the bundle writer refuses to rebuild over this one too); "
            "nothing was written."
        ) from exc
    if bundle_status == "complete":
        raise BackfillError(
            f'run {run_path} holds a complete result bundle (artifact_manifest.json records status "complete"), '
            f"and a complete bundle is immutable: a {GATE_VERDICT_FILENAME} added or rewritten in {stage_path.name} "
            "would stop its manifest verifying (the audit reads canonical-conflict and the run can no longer be "
            "promoted). Nothing was written, and --force does not apply. Its verdicts stay as published; a trunked "
            "run that refuses one (reuse rule 7) trains the node itself."
        )
    layout = StageLayout(stage_path)
    verdict_path = layout.file(GATE_VERDICT_FILENAME)
    config_path = layout.file(STAGE_CONFIG_FILENAME)
    hold_path = layout.file("hold_gate_report.json")
    if verdict_path.is_file() and not force:
        raise BackfillError(f"{verdict_path} already exists; pass --force to re-derive it from the evidence")

    record = _load_json(config_path, what=STAGE_CONFIG_FILENAME)
    if not isinstance(record, Mapping):
        raise BackfillError(f"{config_path} must hold a JSON object")
    try:
        model_id = ModelId.from_record(record)
    except ValueError as exc:
        raise BackfillError(f"stage_config.json does not name its model ({exc})") from exc
    stage_ref = record.get("stage")
    if isinstance(stage_ref, bool) or not isinstance(stage_ref, (int, str)):
        raise BackfillError(f"stage_config.json records no usable stage ({stage_ref!r})")
    try:
        entry = load_stage_manifest(model_id).resolve(stage_ref)
    except StageManifestError as exc:
        raise BackfillError(str(exc)) from exc
    recorded_block = record.get("curriculum")
    if not isinstance(recorded_block, Mapping) or not recorded_block:
        raise BackfillError("stage_config.json records no curriculum block, so the gate the stage ran under is unknown")
    # Decision D-D82's third change (R3): a hold report, panel or probe under its old name, or a renamed
    # [curriculum] key in the record, is read by nothing.  Refused under both --gate modes, so before --gate
    # current replaces the recorded block.
    renamed = renamed_record_notes(
        [name for name in RENAMED_ARTIFACT_NAMES if layout.file(name).is_file()], recorded_block
    )
    if renamed:
        raise BackfillError(
            f"{stage_path} was written before decision D-D82 renamed the hold report files and [curriculum] keys "
            "(its third change, R3): " + "; ".join(renamed) + ". Nothing is backfilled: the verdict would be judged "
            "from files no reader accepts. Retrain the stage in a new run."
        )
    curriculum: Mapping[str, Any] = recorded_block
    if gate == "current":
        curriculum = _current_curriculum_block(model_id, entry.reference)
        logger.info(
            "Judging %s under the checkout's current %s %r gate, not the block its stage_config.json recorded",
            stage_path,
            model_id,
            entry.id,
        )
    # A block the judge would refuse for a retired kind or key is a refusal
    # here, not a FAIL verdict that reads as "judged and failed" to every
    # later --trunk-from.
    retired = retired_gate_declarations(curriculum)
    if retired:
        raise BackfillError(f"the {gate} {entry.id!r} block cannot be judged: " + "; ".join(retired))
    # Recorded as declared (null when undeclared; the judge then fails it).
    gate_kind: Any = curriculum.get("gate_kind")

    handoff = select_handoff_checkpoint(layout.checkpoints)
    if handoff is None:
        raise BackfillError(
            f"{layout.checkpoints} has no complete handoff pair (a checkpoint with its matched _vecnorm.pkl)"
        )
    _, model_stem, normalization = handoff
    model_zip = Path(model_stem + ".zip")
    normalization_path = Path(normalization)

    if gate_kind == RECOVERY_GATE_KIND:
        raise BackfillError(
            f"{entry.id!r} declares {gate_kind}: the policy panel's per-seed successes the frozen "
            "gate_resolution.json is paired against were never persisted, so the verdict cannot be re-derived "
            "from evidence; re-judge the node through the notebook chain, which rolls the panel"
        )
    stance_report: dict[str, Any] | None = None
    rederived_v2: StanceV2Result | None = None
    rederived_certificate: StanceHeadingResult | None = None
    command_report: dict[str, Any] | None = None
    rederived_command: CommandTrackingResult | None = None
    if gate_kind == STANCE_GATE_KIND:
        raise BackfillError(
            f"{gate_kind} cannot bind the report to the selected checkpoint and sidecar. "
            "Re-evaluate the stage under the current gate."
        )
    elif gate_kind == STANCE_GATE_V2_KIND:
        stance_report = _load_json(hold_path, what="hold_gate_report.json")
        if not isinstance(stance_report, Mapping):
            raise BackfillError(f"{hold_path} must hold a JSON object")
        stance_report = dict(stance_report)
        # The judge's own admissibility check, run here so a report that does
        # not describe this gate, measurement, handoff or task -- or that
        # cannot be re-derived from its own rows -- is a REFUSAL naming why;
        # the judge below would otherwise write it as a FAIL verdict, which
        # reads as "judged and failed" to every later --trunk-from.  The
        # re-derivation is kept: its numbers, not the report's result block,
        # are what is copied.
        refusals, rederived_v2 = _admit_stance_v2_report(
            curriculum, stance_report, stage=entry.reference, stage_dir=stage_path
        )
        if refusals:
            raise BackfillError(
                f"{hold_path} cannot back a {gate_kind} verdict under the {gate} "
                f"{entry.id!r} block: {'; '.join(refusals)}. Re-judge the node through the notebook JUDGE branch "
                "/ generate_stage_artifacts, which rolls a fresh panel on the handoff pair under the current gate"
            )
    elif gate_kind == STANCE_HEADING_GATE_KIND:
        certificate_path = layout.file(STANCE_HEADING_REPORT_JSON)
        stance_report = _load_json(certificate_path, what=STANCE_HEADING_REPORT_JSON)
        if not isinstance(stance_report, Mapping):
            raise BackfillError(f"{certificate_path} must hold a JSON object")
        stance_report = dict(stance_report)
        # The judge's own admissibility check, as for v2: a certificate that
        # does not describe this gate, protocol, grid, measurement, handoff or
        # task -- or does not re-derive from its rows -- is a REFUSAL, never a
        # FAIL verdict that reads as "judged and failed".  The re-derivation is
        # kept: its numbers, not the report's result block, are what is copied.
        refusals, rederived_certificate = _admit_stance_heading_report(
            curriculum, stance_report, stage=entry.reference, stage_dir=stage_path
        )
        if refusals:
            raise BackfillError(
                f"{certificate_path} cannot back a {gate_kind} verdict under the {gate} {entry.id!r} block: "
                f"{'; '.join(refusals)}. Re-judge the node through the notebook JUDGE branch / "
                "generate_stage_artifacts, which rolls the six-heading certificate on the handoff pair"
            )
    elif gate_kind == COMMAND_TRACKING_GATE_KIND:
        report_path = layout.file(COMMAND_TRACKING_REPORT_JSON)
        loaded = _load_json(report_path, what=COMMAND_TRACKING_REPORT_JSON)
        if not isinstance(loaded, Mapping):
            raise BackfillError(f"{report_path} must hold a JSON object")
        command_report = dict(loaded)
        # The judge's own admission (D-D61): a report not bound to this gate,
        # handoff choice, task and command, or not re-derivable from its
        # records, is a REFUSAL naming why, never a FAIL verdict.  The
        # re-derivation is kept: its numbers are what is copied.
        refusals, rederived_command = _admit_command_tracking_report(
            curriculum, command_report, stage=entry.reference, stage_dir=stage_path
        )
        if refusals:
            raise BackfillError(
                f"{report_path} cannot back a {gate_kind} verdict under the {gate} {entry.id!r} block: "
                f"{'; '.join(refusals)}. Re-judge the node through the notebook JUDGE branch / "
                "generate_stage_artifacts, which chooses the handoff by the gated statistic and rolls the panel on it"
            )

    stage_config = {
        "name": record.get("name", ""),
        "description": record.get("description", ""),
        "env_kwargs": dict(record.get("reward_weights") or {}),
        "curriculum_kwargs": dict(curriculum),
    }
    run_block = record.get("run") if isinstance(record.get("run"), Mapping) else {}
    timesteps = run_block.get("timesteps", 0) if isinstance(run_block, Mapping) else 0
    try:
        task_digest = evaluation_task_sha256(record, stage=entry.reference)
        if _current_task_sha256(stage_path) != task_digest:
            raise BackfillError(f"{stage_path} task fingerprint disagrees with {STAGE_CONFIG_FILENAME}")
        panels = backfill_evaluation_metrics(
            layout,
            model_id=model_id,
            config=record,
            stage=entry.reference,
            checkpoint=model_zip,
            normalization=normalization_path,
            task_sha256=task_digest,
        )
    except (ResultBundleError, OSError, UnicodeError) as exc:
        raise BackfillError(str(exc)) from exc
    if stance_report is None and command_report is None and "best_model_reward" not in panels:
        raise BackfillError(f"{stage_path} is missing {SELECTED_EVIDENCE_CSV} for the selected handoff pair")
    stage_results = build_stage_results_from_eval_data(
        stage_path, entry.reference, stage_config, timesteps=int(timesteps or 0)
    )
    # The last training evaluation and metrics.json describe different panels. Keep
    # training history, but never fill absent publication metrics from either one.
    for metric in (*SELECTED_METRICS, *FINAL_METRICS):
        stage_results.pop(metric.source, None)
    stage_results.update(panels)

    passed, failures = evaluate_stage_gate(
        curriculum,
        stage_results,
        stage=entry.reference,
        stance_report=stance_report,
        stage_dir=stage_path,
        command_tracking_report=command_report,
    )
    if gate_kind == STANCE_GATE_V2_KIND:
        # The numbers the re-derived verdict was judged on (admitted above).
        stage_results.update(stance_v2_stage_result(stance_report, rederived=rederived_v2))
    elif gate_kind == STANCE_HEADING_GATE_KIND:
        stage_results.update(stance_heading_stage_result(stance_report, rederived=rederived_certificate))
    elif gate_kind == COMMAND_TRACKING_GATE_KIND:
        stage_results.update(command_tracking_stage_result(command_report, rederived=rederived_command))
    stage_results["gate_kind"] = gate_kind
    stage_results["gate_schema_version"] = curriculum.get("gate_schema_version")
    stage_results["gate_passed"] = passed
    stage_results["publication_gate_passed"] = passed
    stage_results["gate_failures"] = failures
    written = write_gate_verdict(
        stage_path,
        model_id=model_id,
        stage=entry.reference,
        stage_id=entry.id,
        gate_kind=gate_kind,
        gate_schema_version=curriculum.get("gate_schema_version"),
        passed=passed,
        failures=failures,
        task_sha256=task_digest,
        judged_by=BACKFILL_JUDGED_BY,
        checkpoint=model_zip,
        normalization=normalization_path,
        # D-A22: the verdict digests the block it was judged under — the
        # recorded one by default, the checkout's under --gate current.
        gate_config=gate_config_view(curriculum),
        stage_result=stage_results,
    )
    logger.info(
        "Backfilled %s: %s gate %s (%s), judged under the %s gate configuration",
        written,
        gate_kind,
        "PASS" if passed else "FAIL",
        "; ".join(failures) if failures else "no failures",
        gate,
    )
    return written


def _current_curriculum_block(model_id: ModelId, stage_ref: "int | str") -> Mapping[str, Any]:
    """The checkout's ``[curriculum]`` block for *model_id*'s *stage_ref* (``--gate current``)."""
    from environments.shared.config import load_all_stages

    try:
        configs = load_all_stages(model_id)
    except Exception as exc:
        raise BackfillError(f"the current {model_id} stage configs cannot be loaded: {exc}") from exc
    current = configs.get(stage_ref)
    if not isinstance(current, Mapping):
        raise BackfillError(
            f"the {model_id} checkout declares no stage {stage_ref!r} (known: {sorted(map(str, configs))}), "
            "so there is no current gate to judge under"
        )
    block = current.get("curriculum_kwargs")
    if not isinstance(block, Mapping) or not block:
        raise BackfillError(f"the current {model_id} stage {stage_ref!r} config declares no [curriculum] block")
    return block


def main(argv: "list[str] | None" = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0])
    parser.add_argument("stage_dir", help="the stage directory to write gate_verdict.json into")
    parser.add_argument(
        "--force",
        action="store_true",
        help=(
            "re-derive even when a gate_verdict.json exists (never in a run whose bundle is complete: that is "
            "refused either way)"
        ),
    )
    parser.add_argument(
        "--gate",
        choices=GATE_SOURCES,
        default="recorded",
        help=(
            "which [curriculum] block to judge under and record (decision D-A22): the block the directory's "
            "stage_config.json recorded (default), or the checkout's current block for the stage — the "
            "re-judge path after a threshold edit"
        ),
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    try:
        written = backfill_gate_verdict(args.stage_dir, force=args.force, gate=args.gate)
    except BackfillError as exc:
        logger.error("Refusing to backfill %s: %s", args.stage_dir, exc)
        return 1
    print(written)
    return 0


if __name__ == "__main__":
    sys.exit(main())
