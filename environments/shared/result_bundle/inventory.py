"""Artifact roles and filename requirements for the bundle audit and run reports.

The inventory describes files by name. It never loads a checkpoint, hashes
a file or decides whether a run can resume or qualifies for publication.
"""

from __future__ import annotations

import fnmatch
from collections.abc import Mapping, Set
from functools import lru_cache
from pathlib import Path, PurePosixPath
from typing import Any

from ..curriculum.command_tracking_evidence import COMMAND_TRACKING_PANEL_CSV
from ..curriculum.command_tracking_gate import COMMAND_TRACKING_GATE_KIND
from ..curriculum.gate_schema import RENAMED_ARTIFACT_NAMES
from ..curriculum.recovery_gate import RECOVERY_GATE_KIND
from ..curriculum.stance_gate import STANCE_GATE_KIND
from ..curriculum.stance_gate_v2 import STANCE_GATE_V2_KIND
from ..curriculum.stance_heading_gate import STANCE_HEADING_GATE_KIND, STANCE_HEADING_PANEL_CSV
from ..model_id import ModelId
from ..policy_loading import _periodic_sidecar_checkpoint, checkpoint_kind, vecnorm_sidecar_candidates
from ..run_layout import (
    CHECKPOINTS_DIRNAME,
    DEFAULT_MANIFEST_NAME,
    DEFAULT_PROVENANCE_NAME,
    EPISODE_LEDGERS,
    FIGURES_DIRNAME,
    FINAL_EVIDENCE_CSV,
    FINAL_PAIR_SUFFIX,
    GATE_RESOLUTION_FILENAME,
    HOLD_PANEL_CSV,
    MEDIA_STATUS_FILENAME,
    PUBLICATION_DIRNAME,
    README_FILENAME,
    RECOVERY_PANEL_CSV,
    RECOVERY_SHOVES_CSV,
    REPLAYS_DIRNAME,
    REPORTS_DIRNAME,
    SELECTED_EVIDENCE_CSV,
    STAGE_CONFIG_FILENAME,
    STAGES_DIRNAME,
    TRAINING_HISTORY_DIRNAME,
    TRAINING_HISTORY_FILES,
    TRAINING_HISTORY_HTML,
    RunLayout,
    StageLayout,
    stage_bucket,
)
from ..stage_manifest import (
    LEGACY_STAGE_IDS,
    StageManifest,
    StageManifestError,
    is_positioned_stage,
    load_stage_manifest,
    stage_label,
    stage_ref_from_dirname,
)
from .constants import ANCESTOR_RECORD_NAME, ANCESTORS_DIRNAME, TRUNK_RECORD_NAME
from .gate_verdict import GATE_VERDICT_FILENAME

EVALUATION_CSVS = (SELECTED_EVIDENCE_CSV, FINAL_EVIDENCE_CSV)
_GATE_EVIDENCE = {
    STANCE_GATE_KIND: (HOLD_PANEL_CSV,),
    STANCE_GATE_V2_KIND: (HOLD_PANEL_CSV,),
    STANCE_HEADING_GATE_KIND: (STANCE_HEADING_PANEL_CSV,),
    COMMAND_TRACKING_GATE_KIND: (COMMAND_TRACKING_PANEL_CSV,),
    RECOVERY_GATE_KIND: (GATE_RESOLUTION_FILENAME, RECOVERY_PANEL_CSV, RECOVERY_SHOVES_CSV),
}
_MEDIA_ROLES = {"figure", "training_history", "replay", "media_status"}

#: What each role means.  Every file a run holds is one of these, or ``unclassified``.
ROLES = {
    "bundle": "the result bundle's run-level files",
    "provenance": "what the run is and where it came from",
    "fingerprint": "the plant and task identities a node was trained on",
    "config": "the node's recorded configuration, and the gate resolution frozen before it trained",
    "verdict": "the node's gate verdict",
    "handoff": "the record of the checkpoint pair a stage hands on, chosen by its gated statistic",
    "certificate": "the certification report the gate judged",
    "evidence": "the per-episode evidence the bundle audit recomputes",
    "ledger": "the records training writes as it goes",
    "baseline": "the zero-action baseline the stage-1 gate is calibrated against",
    "checkpoint": "a policy checkpoint",
    "normalization": "a checkpoint's VecNormalize statistics",
    "tensorboard": "TensorBoard event files",
    "figure": "a stage figure",
    "training_history": "the stage-end training-history report",
    "replay": "a replay video or its per-frame stance CSV",
    "trace": "the step trace a report-only figure is drawn from",
    "probe": "a report-only hold probe",
    "media_status": "the record of a stage's figure and replay steps: each one's start, host and outcome",
    "summary_text": "a human-readable summary",
    "ancestor_record": "the record of a node reused from another run",
    "report_only": "a sidecar no reader names by a fixed path",
    "renamed": "a hold report, panel or probe file named before decision D-D82 renamed it: listed, never read",
}
UNCLASSIFIED = "unclassified"

#: Every file name a run or stage directory holds, in every layout generation: ``(scope, pattern, role)``.
#: ``scope`` is ``run`` (the run directory), ``stage`` (a stage directory: ``NN_<stage_id>/`` from 2026-08-20,
#: ``stage<N>/`` or a bare reserved id before) or ``ancestor`` (``ancestors/<stage_id>/``).  A pattern without a
#: slash names a file in the scope's root; one with a slash a path below it, where ``*`` also crosses directories.
#: The first match wins.  Built from the writers, which the comments name; a name none of them writes is
#: ``unclassified``, a warning in the report, never an error.
ARTIFACT_ROLES: tuple[tuple[str, str, str], ...] = (
    # Run level.  provenance.json: result_bundle/provenance.initialize_result_bundle (the training session, before
    # training) and update_provenance (the bundle writer).  trunk_run.json: result_bundle/trunk_record.
    ("run", DEFAULT_PROVENANCE_NAME, "provenance"),
    ("run", TRUNK_RECORD_NAME, "provenance"),
    # reporting/bundles.save_result_bundle: plant_identity.json, collected_results.csv (csv_output.save_results_csv),
    # summary.json (whenever a deliverable is certified) and artifact_manifest.json, written last
    # (result_bundle/manifest.write_artifact_manifest).  train_base.train_curriculum also writes the run's
    # plant_identity.json (the command-line curriculum).
    ("run", "plant_identity.json", "fingerprint"),
    ("run", "collected_results.csv", "bundle"),
    ("run", "summary.json", "bundle"),
    ("run", DEFAULT_MANIFEST_NAME, "bundle"),
    # reporting/text_summaries.write_training_summary.
    ("run", "training_summary.txt", "summary_text"),
    ("run", README_FILENAME, "summary_text"),
    # scripts/zero_action_baseline.preflight copies the model's baseline into the run; curriculum/baseline_watch
    # reads it during training.
    ("run", "zero_action_baseline.json", "baseline"),
    # train_base.train_curriculum (the command-line curriculum): one row per stage.
    ("run", "curriculum_results.csv", "ledger"),
    # environments/shared/ancestors.record_ancestor: ancestor.json and verbatim copies of the ancestor stage's
    # ANCESTOR_COPIED_FILES (gate_verdict.json, stage_config.json, task_fingerprint.json, plant_identity.json).
    ("ancestor", ANCESTOR_RECORD_NAME, "ancestor_record"),
    ("ancestor", GATE_VERDICT_FILENAME, "ancestor_record"),
    ("ancestor", STAGE_CONFIG_FILENAME, "ancestor_record"),
    ("ancestor", "task_fingerprint.json", "ancestor_record"),
    ("ancestor", "plant_identity.json", "ancestor_record"),
    # Stage level.  config.save_stage_config (train_base.train, and scripts/widen_checkpoint for a widened root).
    ("stage", STAGE_CONFIG_FILENAME, "config"),
    ("stage", "plant_identity.json", "fingerprint"),
    ("stage", "task_fingerprint.json", "fingerprint"),
    # harnesses/freeze_recovery_gate: a frozen-null gate's resolution, frozen before the node trains.
    ("stage", GATE_RESOLUTION_FILENAME, "config"),
    # result_bundle/gate_verdict.write_gate_verdict, called by reporting/stage_artifacts._write_stage_gate_verdict
    # (and scripts/backfill_gate_verdict.py).
    ("stage", GATE_VERDICT_FILENAME, "verdict"),
    # reporting/stance_report.write_stance_gate_report and write_stance_heading_report, called by
    # stage_artifacts._write_stance_gate_report / _write_stance_heading_certificate.  A locomote stage's
    # command_tracking/v1 report (decision D-D61): command_tracking_report.write_command_tracking_report, called by
    # stage_artifacts._write_command_tracking_report (generate_stage_artifacts, and train_base's command-line judge),
    # beside its panel (command_tracking_evidence.COMMAND_TRACKING_REPORT_TXT, _JSON and _PANEL_CSV).
    ("stage", "hold_gate_report.txt", "certificate"),
    ("stage", "hold_gate_report.json", "certificate"),
    ("stage", "hold_heading_report.txt", "certificate"),
    ("stage", "hold_heading_report.json", "certificate"),
    ("stage", "command_tracking_report.txt", "certificate"),
    ("stage", "command_tracking_report.json", "certificate"),
    # Their per-episode evidence (stance_report.write_stance_panel_evidence, _write_stance_heading_panel_evidence,
    # the command-tracking panel); csv_output.save_evaluation_episodes (stage_artifacts.evaluate_stage_checkpoints;
    # before decision D-D59 removed the hunt nodes and their task_success/v1 gate, also train_base's post-training
    # panel and stage_artifacts' task-success roll, whose evaluation_selected.csv the runs that trained a hunt keep);
    # recovery_evaluation.write_recovery_evidence (recovery_<panel>_<controller>.csv).
    ("stage", HOLD_PANEL_CSV, "evidence"),
    ("stage", STANCE_HEADING_PANEL_CSV, "evidence"),
    ("stage", COMMAND_TRACKING_PANEL_CSV, "evidence"),
    *(("stage", name, "evidence") for name in EVALUATION_CSVS),
    ("stage", "recovery_*.csv", "evidence"),
    # The command-tracking chart episodes' step trace (command_tracking_trace.write_command_tracking_trace, after the
    # verdict), which visualization.plot_command_tracking reads by its fixed path; nothing judges or publishes it.
    ("stage", "command_tracking_trace.csv", "trace"),
    # The report-only probes stage_artifacts._run_stance_probes rolls last (stance_report.write_action_filter_sweep,
    # write_constant_hold_probe, write_constant_hold_ablation, write_impulse_probe, write_heading_probe).
    ("stage", "hold_gate_probe_*.txt", "probe"),
    ("stage", "hold_gate_probe_*.json", "probe"),
    ("stage", "hold_heading_probe.txt", "probe"),
    ("stage", "hold_heading_probe.json", "probe"),
    # Named before decision D-D82 renamed them (gate_schema.RENAMED_ARTIFACT_NAMES): listed, never read (D-D82 as
    # amended 2026-12-10 (R3) (vi)).
    *(("stage", old, "renamed") for old in RENAMED_ARTIFACT_NAMES),
    # Report-only sidecars include the handoff step used by saturation_summary, scripts/widen_checkpoint's report and the
    # stage_result.json the JAX stage writer (save_jax_stage_artifacts) wrote until decision D-D17 retired it.
    ("stage", "handoff_in_training.json", "report_only"),
    ("stage", "widen_report.json", "report_only"),
    ("stage", "stage_result.json", "report_only"),
    # The in-run K3 noise panel (environments/shared/k3_panel.py, decision D-D48), retired by the maintainer's
    # decision of 2026-11-26: k3_panel.csv, k3_panel.json and the k3_panel.prior_<stamp> copies a resume set aside.
    # The runs it ran in keep them; nothing reads them.
    ("stage", "k3_panel.csv", "report_only"),
    ("stage", "k3_panel.json", "report_only"),
    ("stage", "k3_panel.prior_*", "report_only"),
    # The media steps' record (media_runtime.MediaStatus, written by stage_artifacts' figure and replay steps, from
    # generate_stage_artifacts and regenerate_stage_media): each step's start, host and outcome.  Read by
    # build_run_index, which warns of a step that did not finish, and by the SB3 notebook's media repair step.
    ("stage", MEDIA_STATUS_FILENAME, "media_status"),
    # reporting/text_summaries.write_stage_summary.
    ("stage", "stage_summary.txt", "summary_text"),
    # Written during training: SB3's EvalCallback (published by train_base's PublishEvalArtifactsCallback);
    # diagnostics.DiagnosticsCallback (and the prior file it copies aside on a resume); eval_diagnostics'
    # StageGatePlateauCallback and its evaluation ledger; rollout_ledger; policy_probe; curriculum/progress_report;
    # curriculum/hop_watch; train_base's post-training panels (metrics.json, the command-line trainer).
    *(("stage", name, "ledger") for name in TRAINING_HISTORY_FILES),
    ("stage", "diagnostics.prior_*.npz", "ledger"),
    ("stage", "eval_robot_health.csv", "ledger"),
    ("stage", "eval_robot_joints.csv", "ledger"),
    ("stage", "eval_robot_parts.csv", "ledger"),
    ("stage", "eval_robot_power.csv", "ledger"),
    ("stage", "robot_calibration.json", "report_only"),
    ("stage", "robot_hardware.json", "report_only"),
    ("stage", "robot_rating_profile.json", "report_only"),
    ("stage", "progress.json", "ledger"),
    ("stage", "hop_watch.json", "ledger"),
    ("stage", "metrics.json", "ledger"),
    # models/: SB3's EvalCallback and SaveVecNormalizeCallback (best_model), curriculum/checkpoints'
    # RobustBestModelCallback (robust_best_model), SB3's CheckpointCallback (<label>_<N>_steps.zip and
    # <label>_vecnormalize_<N>_steps.pkl), train_base's final save (<label>_final.zip, <label>_final_vecnorm.pkl).
    # A checkpoint resolves as .zip or .pkl (reporting/bundles._resolve_model_artifact); the statistics first.
    # models/handoff_choice.json: curriculum/checkpoints.write_handoff_choice (command_tracking_report.
    # choose_command_handoff, decision D-D61; handoff_choice.choose_stance_heading_handoff and
    # choose_recovery_handoff, D-D80), which select_handoff_checkpoint honours.
    ("stage", "models/handoff_choice.json", "handoff"),
    ("stage", "models/*_vecnorm.pkl", "normalization"),
    ("stage", "models/*_vecnormalize_*_steps.pkl", "normalization"),
    ("stage", "models/*.zip", "checkpoint"),
    ("stage", "models/*.pkl", "checkpoint"),
    # SB3's tensorboard_log (train_base), synced by tb_sync.
    ("stage", "tensorboard/*", "tensorboard"),
    # stage_layout: figures/training_history/ (stage_artifacts._write_training_history), figures/ (the
    # visualization plots generate_stage_artifacts draws, and stage_artifacts.write_command_tracking_figures'
    # command_tracking.png and command_gate_progress.png) and replays/ (evaluation.record_stage_video).
    ("stage", f"{FIGURES_DIRNAME}/{TRAINING_HISTORY_DIRNAME}/*", "training_history"),
    ("stage", f"{FIGURES_DIRNAME}/*", "figure"),
    ("stage", f"{REPLAYS_DIRNAME}/*.mp4", "replay"),
    ("stage", f"{REPLAYS_DIRNAME}/*.csv", "replay"),
    # Before stage_layout, the same artifacts sat in the stage root (iter_replay_files reads them).
    ("stage", "*.mp4", "replay"),
    ("stage", "*_stance.csv", "replay"),
    ("stage", "*.png", "figure"),
)


@lru_cache(maxsize=16)
def manifest_for_model(model_id: "ModelId | None") -> "StageManifest | None":
    """The model's stage manifest, or ``None`` for no model or one without a manifest (read once per model)."""
    if model_id is None:
        return None
    try:
        return load_stage_manifest(model_id)
    except (StageManifestError, OSError, ValueError):
        return None


@lru_cache(maxsize=256)
def stage_id_for_directory(name: str, model_id: ModelId | None = None, *, structured: bool = False) -> str | None:
    """The stage id a run-directory child named *name* holds, in any layout generation, or ``None``.

    ``stage_manifest.stage_ref_from_dirname`` recognises the name: with the
    model's manifest, any id it declares; then, as without one, the reserved
    ids, so a node the manifest no longer declares still reads as its stage:
    the hunt's ``behavior`` (legacy stage 3), which decision D-D59 removed
    from every manifest, and which the runs that trained it keep as
    ``03_behavior/``, ``04_behavior/``, ``stage3/`` or ``behavior/``.
    """
    if structured and not is_positioned_stage(name):
        return None
    manifest = manifest_for_model(model_id)
    ref = None
    if manifest is not None:
        try:
            ref = stage_ref_from_dirname(name, model_id=model_id)
        except StageManifestError:
            ref = None
    if ref is None:
        ref = stage_ref_from_dirname(name)
    if ref is None:
        return None
    if manifest is not None:
        try:
            return manifest.resolve(ref).id
        except (StageManifestError, KeyError, ValueError):
            pass
    return LEGACY_STAGE_IDS.get(ref, str(ref)) if isinstance(ref, int) else str(ref)


def _matches(pattern: str, relative: str) -> bool:
    if "/" not in pattern:
        return "/" not in relative and fnmatch.fnmatchcase(relative, pattern)
    return fnmatch.fnmatchcase(relative, pattern)


def artifact_role(scope: str, relative: str) -> str:
    for rule_scope, pattern, role in ARTIFACT_ROLES:
        if rule_scope == scope and _matches(pattern, relative):
            return role
    return UNCLASSIFIED


def classify(path: str, *, model_id: "ModelId | None" = None) -> tuple["str | None", str]:
    """The stage id and the role of the file at *path*, a POSIX path relative to its run directory.

    The stage id is ``None`` for a run-level file.  A name no writer writes
    is :data:`UNCLASSIFIED`.
    """
    parts = PurePosixPath(path).parts
    if not parts:
        return None, UNCLASSIFIED
    if len(parts) == 1:
        return None, artifact_role("run", parts[0])
    if len(parts) == 2 and parts[0] == PUBLICATION_DIRNAME:
        role = artifact_role("run", parts[1])
        return None, role if role == "bundle" else UNCLASSIFIED
    if len(parts) >= 4 and parts[0] == STAGES_DIRNAME:
        stage_id = stage_id_for_directory(parts[1], model_id, structured=True)
        if stage_id is None:
            return None, UNCLASSIFIED
        if parts[2] == CHECKPOINTS_DIRNAME:
            return stage_id, artifact_role("stage", "/".join(("models", *parts[3:])))
        if parts[2] == stage_bucket(parts[3]):
            role = artifact_role("stage", "/".join(parts[3:]))
            if role not in _MEDIA_ROLES and parts[3] != "models":
                return stage_id, role
        return stage_id, UNCLASSIFIED
    if parts[0] == ANCESTORS_DIRNAME and len(parts) == 3:
        return parts[1], artifact_role("ancestor", parts[2])
    if parts[0] == REPORTS_DIRNAME and len(parts) >= 3:
        # Generated files may describe a stage but never stand in for its evidence.
        stage_id = stage_id_for_directory(parts[1], model_id)
        role = artifact_role("stage", "/".join(parts[2:]))
        if stage_id and role in _MEDIA_ROLES:
            return stage_id, role
        return None, UNCLASSIFIED
    stage_id = stage_id_for_directory(parts[0], model_id)
    if stage_id is None:
        return None, UNCLASSIFIED
    return stage_id, artifact_role("stage", "/".join(parts[1:]))


def _checkpoint_pairs(directory: str, files: Set[str]) -> list[dict[str, Any]]:
    """Match the trainer's names within one directory, including either half of a broken pair."""
    names = {path[len(directory) + 1 :] for path in files if path.startswith(directory + "/")}
    stems = set()
    for name in names:
        if "/" in name:
            continue
        if name.endswith(".zip"):
            stems.add(name.removesuffix(".zip"))
        elif name.endswith("_vecnorm.pkl"):
            stems.add(name.removesuffix("_vecnorm.pkl"))
        elif stem := _periodic_sidecar_checkpoint(name):
            stems.add(stem)

    pairs = []
    for stem in sorted(stems):
        checkpoint = f"{stem}.zip"
        kind = checkpoint_kind(Path(checkpoint))
        if kind is None:
            continue
        # Use the loader's priority when a curated copy and a periodic sidecar
        # both exist. If neither exists, show the name written by the trainer.
        candidates = vecnorm_sidecar_candidates(stem)
        normalization = next((name for name in candidates if name in names), candidates[-1])
        pairs.append(
            {
                "kind": kind[0],
                "step": kind[1],
                "checkpoint": f"{directory}/{checkpoint}",
                "normalization": f"{directory}/{normalization}",
                "missing": [f"{directory}/{name}" for name in (checkpoint, normalization) if name not in names],
            }
        )
    return pairs


def final_evaluation_pair(layout: StageLayout, stage: int | str, *, jax: bool = False) -> tuple[Path, Path | None]:
    """The terminal pair keeps its canonical name even when it also won the handoff."""
    stem = layout.checkpoints / f"{stage_label(stage)}{FINAL_PAIR_SUFFIX}"
    if jax:  # Retired JAX bundles contain a single policy pickle.
        return Path(f"{stem}.pkl"), None
    return Path(f"{stem}.zip"), Path(f"{stem}_vecnorm.pkl")


def certification_files(stage: StageLayout) -> list[Path]:
    """Base files the manifest must declare for a publishable stage in this layout."""
    paths = [stage.file(name) for name in (STAGE_CONFIG_FILENAME, *EVALUATION_CSVS)]
    verdict = stage.file(GATE_VERDICT_FILENAME)
    if stage.structured or verdict.is_file():
        paths.append(verdict)
    return paths


def stage_inventory(
    layout: RunLayout,
    node: Mapping[str, Any],
    files: Set[str],
    *,
    certified: bool,
    selected: Mapping[str, Any],
    media: Mapping[str, str],
    missing_media: list[str],
) -> dict[str, Any]:
    """File presence for an own node. A reused ancestor's source files belong to its original run."""
    stage = StageLayout(layout.stages_dir / node["dir"])

    def relative(path: Path) -> str:
        return path.relative_to(layout.run_dir).as_posix()

    # Only a passing claim calls for proof. The bundle validator also checks
    # the gate, identities, hashes and the contents of the episode files.
    required: set[str] = set()
    if certified or node["passed"] is True:
        required.update(relative(path) for path in certification_files(stage))
        required.update(relative(stage.file(name)) for name in _GATE_EVIDENCE.get(node["gate_kind"], ()))
        for path in (
            node["handoff"],
            node["normalization"],
            selected.get("model_path"),
            selected.get("normalization_path"),
        ):
            if isinstance(path, str) and path:
                required.add(path)

    history = [relative(stage.file(name)) for name in TRAINING_HISTORY_FILES]
    reports = layout.stage_reports(stage.stage_dir)
    missing = [relative(reports / name) for name in missing_media]
    if media and any(relative(stage.file(name)) in files for name in EPISODE_LEDGERS):
        page = relative(reports / FIGURES_DIRNAME / TRAINING_HISTORY_DIRNAME / TRAINING_HISTORY_HTML)
        if page not in files:
            missing.append(page)
    return {
        "certification": {"required": sorted(required), "missing": sorted(required - files)},
        "resume": {
            "pairs": _checkpoint_pairs(relative(stage.checkpoints), files),
            "history": [path for path in history if path in files],
            "missing_history": [path for path in history if path not in files],
        },
        "presentation": {
            "media": media,
            "missing": sorted(set(missing)),
            "missing_probes": node["missing_probes"],
        },
    }
