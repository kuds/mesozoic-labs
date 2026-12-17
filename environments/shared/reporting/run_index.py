"""Read a run's small records to build its report and the model index.

New runs keep their summary, file index and generated media in the run's
``reports/`` directory. Historical runs keep their pages in a mirror of the
run path under ``<model>/reports/``. The model index links to both layouts.
``run_layout.RunLayout`` selects the paths from provenance. This module reads
the records and ``scripts/run_report.py`` writes the pages.

Run states (:func:`run_state`), from the files a run holds:

* ``complete``, ``partial`` and ``failed``: the status its
  ``artifact_manifest.json`` records (``result_bundle.read_bundle_status``);
  ``failed`` is a bundle in which no deliverable is certified;
* ``bundle_unreadable``: an ``artifact_manifest.json`` that cannot be read or
  records another status, so the bundle's status is unknown;
* without a manifest, by the most advanced stage directory:
  ``judged_no_bundle`` (a stage holds ``gate_verdict.json``),
  ``post_training_cut`` (evaluation CSVs, ``evaluation_selected.csv`` or
  ``evaluation_final.csv``, but no verdict), ``training_cut`` (a checkpoint in
  ``models/``, no evaluation) and ``empty`` (nothing trained: at most the
  records written before training, or the ``ancestors/`` records of reused
  nodes).

The model index adds one group, ``unreadable``, for a run whose records
raised something unforeseen while the index read them; its row shows the
error.

The states describe files, not history.  A run's ``layout`` is the
generation of its stage directories: ``NN_<stage_id>`` (from 2026-08-20),
``stage<N>`` or ``bare <stage_id>`` (both older than ``gate_verdict.json``,
so a finished run of theirs reads as ``training_cut`` or
``post_training_cut``, and its report says so), or ``none``.

A run is *stranded* (:func:`plant_drift`) when the plant it recorded (its
``provenance.json``'s, else a ``plant_identity.json``) is not the model's
current plant, as the committed generated plant manifest gives it: none of
its checkpoints loads on this checkout, so its page names no step that
re-enters, resumes or re-rolls it, its certified deliverables are a record,
and its index row says ``stranded``.  Every run written before decision
D-D59 is stranded: all seven plants moved and every checkpoint of every
model was stranded once (``configs/plant_versions.toml``, note 24).  Those
runs keep what the hunt nodes wrote, such as ``03_behavior/`` or
``04_behavior/`` and their ``task_success/v1`` evidence
(``evaluation_selected.csv``): a stage directory of a reserved id the
model's manifest no longer declares still reads as its stage, after the
declared ones, and its page says no chain walks or reuses it.  A run that is
not stranded but whose ``provenance.json`` records another plant identity
than the one a new run records (:func:`reentry_drift`: a change to the
plant's appearance or source files alone) keeps checkpoints that load, and
no notebook session re-enters it (``result_bundle.initialize_result_bundle``
compares the whole identity), so its page names no step that does either.
Such a run, or a stranded one, whose manifest cannot be read gets one step:
restoring the manifest, which re-enters nothing.  A judged run without a
bundle that also holds a node trained and not judged gets that node's step
(the chain loop's, or the resume step's), not the publisher, which
refuses it until the node is judged.  Where the plant contract cannot be
imported (MuJoCo is not installed), the current plant is unknown: the page
says so and claims nothing either way.

A node a run holds as an ``ancestors/<stage_id>/`` record is reused, whatever
else the run holds: when the run also holds its own stage directory for the
node (its own verdict failed or no longer passed the reuse rule, and the chain
loop reused the trunk's certified node), the record stands for the node, as
the bundle writer reads it, and the report names that directory as kept but
not published and reads nothing else from it.

The report expects a hold stage's declared probes
(``stage_artifacts.declared_stance_probes``) only when
``generate_stage_artifacts`` judged it (its verdict's ``judged_by``), since
that is the one path that rolls them; the command-line curriculum's judge
writes the certificate and rolls no probe.

A hold file named before decision D-D82's third change (R3) is listed under
``renamed`` and explained once per stage, never read; the stage's warning
also names each renamed ``[curriculum]`` key its ``stage_config.json``
records (``gate_schema.renamed_record_notes``), except for a kept stage
directory, whose warning names its files alone (the warning does not
consult its ``stage_config.json``).

A run of the certification tree that ``run_exclusions.excluded_run_reason``
names (the nine r10 hold screens, and runs built on them) never counts, and
its row and page say so.

Cost: every reader here opens only small records (``provenance.json`` once
per run, ``trunk_run.json``, ``stage_config.json`` once per stage,
``gate_verdict.json``, ``ancestor.json``, each stage's ``media_status.json``
(``media_runtime.read_media_status``), the certificate and probe ``.txt``
reports) and the artifact manifest, and lists the run's files.  A model
index row reads less: the manifest's status, ``provenance.json``, each
stage's ``gate_verdict.json``, the names under ``ancestors/``, and for a run
of the certification tree what ``run_exclusions.excluded_run_reason`` reads
(``provenance.json`` and each stage's ``stage_config.json`` and
``gate_verdict.json``); a run whose ``provenance.json`` records no plant
also reads a ``plant_identity.json``.  The committed generated plant
manifest is read once per process.  Sizes and digests come from
``artifact_manifest.json`` when the run has one; nothing is ever hashed.  A
partial, cut-off, legacy or empty run is a state the report names, with the
next step for an unfinished one; a file that cannot be read is a warning in
the report, never an error.
"""

from __future__ import annotations

import fnmatch
import os
import re
from functools import lru_cache
from pathlib import Path, PurePosixPath
from typing import Any, Mapping, Sequence

from ..curriculum.gate_schema import RENAMED_ARTIFACT_NAMES, renamed_record_notes
from ..file_io import read_json_object
from ..model_id import ModelId
from ..result_bundle import (
    ANCESTOR_RECORD_NAME,
    ANCESTORS_DIRNAME,
    DEFAULT_MANIFEST_NAME,
    DEFAULT_PROVENANCE_NAME,
    GATE_VERDICT_FILENAME,
    TRUNK_RECORD_NAME,
    ResultBundleError,
    read_bundle_status,
    read_gate_verdict,
)

# Ignore the same filesystem litter as the manifest.
from ..result_bundle.manifest import _is_ignored_litter
from ..run_exclusions import excluded_commit_reason, excluded_stage_records_reason
from ..run_layout import (
    CHECKPOINTS_DIRNAME,
    CONFIG_DIRNAME,
    EVALUATION_DIRNAME,
    LEGACY_REPORT_FILENAME,
    PUBLICATION_DIRNAME,
    README_FILENAME,
    STAGES_DIRNAME,
    SUMMARY_FILENAME,
    TRAINING_DIRNAME,
    RunLayout,
    StageLayout,
    stage_file,
)
from ..run_layout import INDEX_JSON_FILENAME as INDEX_JSON_FILENAME
from ..run_layout import REPORTS_DIRNAME as REPORTS_DIRNAME
from ..run_tree import RUN_TREES as RUN_TREES
from ..run_tree import run_kind_of, run_placement_error
from ..stage_manifest import (
    LEGACY_STAGE_IDS,
    StageManifest,
    StageManifestError,
    load_stage_manifest,
    retired_stage_dir_message,
)
from ..stage_manifest import stage_ref_from_dirname as _stage_ref_from_dirname
from . import stage_layout
from .media_runtime import (
    MEDIA_STATUS_FILENAME,
    UNFINISHED_MEDIA_STATUSES,
    media_coverage_in,
    read_media_status_in,
    unfinished_media_entries,
)

INDEX_MD_FILENAME = "INDEX.md"
REPORT_FILENAME = LEGACY_REPORT_FILENAME
RUN_INDEX_SCHEMA = "mesozoic.run-index/v1"
MODEL_INDEX_SCHEMA = "mesozoic.model-index/v1"

COMPLETE = "complete"
PARTIAL = "partial"
FAILED = "failed"
BUNDLE_UNREADABLE = "bundle_unreadable"
JUDGED_NO_BUNDLE = "judged_no_bundle"
POST_TRAINING_CUT = "post_training_cut"
TRAINING_CUT = "training_cut"
EMPTY = "empty"
#: Every run state, in the order the model index groups them.
RUN_STATES = (COMPLETE, PARTIAL, FAILED, JUDGED_NO_BUNDLE, POST_TRAINING_CUT, TRAINING_CUT, BUNDLE_UNREADABLE, EMPTY)
#: No run state: the model index's group for a run whose records raised while the index read them.
UNREADABLE = "unreadable"
#: The model index's groups, in order: every run state, then :data:`UNREADABLE`.
INDEX_STATES = (*RUN_STATES, UNREADABLE)
#: What each state means, from the files alone, as the report prints it (the module docstring has the rules).
STATE_DESCRIPTIONS = {
    COMPLETE: "the bundle is complete: its target and every deliverable it records are certified",
    PARTIAL: "the bundle is partial: at least one deliverable it records is certified, and its target or another "
    "deliverable it records is not",
    FAILED: "the bundle is failed: no deliverable it records is certified",
    BUNDLE_UNREADABLE: "the run's artifact_manifest.json cannot be read or records another status, so the bundle's "
    "status is unknown",
    JUDGED_NO_BUNDLE: "a stage holds gate_verdict.json, and the run holds no bundle (artifact_manifest.json)",
    POST_TRAINING_CUT: "a stage holds an evaluation CSV, and no stage holds a gate verdict nor the run a bundle",
    TRAINING_CUT: "a stage holds a checkpoint, and no stage holds an evaluation CSV or a gate verdict nor the run a "
    "bundle",
    EMPTY: "no stage holds a checkpoint and the run holds no bundle: nothing trained here",
    UNREADABLE: "the index could not read the run's records; its row shows the error",
}
#: A run's layout: the generation of its stage directories (:func:`_layout`).
LAYOUT_NN = "NN_<stage_id>"
LAYOUT_STAGE_N = "stage<N>"
LAYOUT_BARE = "bare <stage_id>"
LAYOUT_NONE = "none"
#: The layouts older than ``gate_verdict.json``: a finished run of theirs holds no verdict.
_OLDER_LAYOUTS = (LAYOUT_STAGE_N, LAYOUT_BARE)
_NN_DIRNAME = re.compile(r"[0-9]{2}_[a-z][a-z0-9_]*")
_STAGE_N_DIRNAME = re.compile(r"stage[0-9]+")
#: The prefix of every ``judged_by`` the command-line curriculum records (train_base's
#: CURRICULUM_MANAGER_JUDGED_BY, STANCE_V2_POST_TRAINING_JUDGED_BY, STANCE_HEADING_POST_TRAINING_JUDGED_BY and
#: COMMAND_TRACKING_POST_TRAINING_JUDGED_BY); it rolls no hold probe.
_COMMAND_LINE_JUDGED_BY = "train_base.train_curriculum/"
#: The remedy a media step that did not finish names while the run's bundle is not complete.
MEDIA_REPAIR_REMEDY = (
    'select `MODE = "repair"` in the SB3 notebook to draw missing figures and replays '
    "before publishing. A completed bundle can no longer take them"
)
#: What a ``warned`` media step says: it finished, and drawing it again would repeat it.
WARNED_MEDIA_NOTE = (
    "the step finished, without the replay it skipped: a pair with no matched observation statistics would be "
    "skipped again, so the media repair step does not draw it again"
)
#: What a stage judged by the SB3 notebook says when it holds no ``media_status.json`` and lacks its figures or
#: replays: judged before the media record existed (2026-12-10), or the process ended between its verdict and its
#: first media step.  Counted with :data:`UNFINISHED_MEDIA_STATUSES` for the Next line.
NO_MEDIA_RECORD = "missing"
#: The media warning's note for a run no notebook session re-enters (stranded, or re-entry refused).
CLOSED_RUN_MEDIA_NOTE = (
    "no notebook session re-enters this run (above), so its media cannot be drawn into it again; a new run draws "
    "its own"
)
#: The media warning's note while the run's artifact_manifest.json cannot be read.
UNREADABLE_BUNDLE_MEDIA_NOTE = (
    "restore artifact_manifest.json first, as the Next line says: the media repair step reads the bundle's status "
    "and refuses the run until then"
)
#: The media warning's note for a stage directory an ancestors/ record stands for: not published, not repaired.
NOT_PUBLISHED_MEDIA_NOTE = (
    "an ancestors/ record stands for this node, so this stage directory is not published and the media repair step "
    "leaves it alone"
)
#: The Next line's opening for a run, not yet sealed complete, with a stage whose media step did not finish.
MEDIA_FIRST_STEP = (
    'Next: first use `MODE = "repair"` with `RUN_ID = "{run_id}"` to restore missing figures '
    "or replays for {stages}. Then "
)
#: What finishes a run in each unfinished state, for a run of a notebook tree (``{run_id}`` is its directory name).
NEXT_STEPS = {
    JUDGED_NO_BUNDLE: 'Next: set `MODE = "publish"` and `RUN_ID = "{run_id}"` in the SB3 notebook '
    "and select Run all. This writes the training summary and the bundle from the verdicts the run holds, once every "
    "node of `BEHAVIOR`'s chain down to its first failed verdict is judged here or reused (it refuses the run "
    "otherwise). Training or judging a further node in this run also writes them",
    POST_TRAINING_CUT: 'Next: set `MODE = "train"` and `RUN_ID = "{run_id}"` in the SB3 notebook and select Run all. '
    "The trainer judges a node with an intact final pair and no verdict, then saves the bundle",
    TRAINING_CUT: 'Next: set `RUN_ID = "{run_id}"` in the SB3 notebook. To resume an interrupted '
    "PPO stage, choose `resume` mode, set `STAGE_OVERRIDE` to its stage ID and `TRUNK_FROM` to the value in `trunk_run.json`. "
    "Select Run all to finish training and judge the node. An interrupted SAC stage needs a new run",
    BUNDLE_UNREADABLE: "Next: nothing writes into this run while its bundle's status is unknown: the bundle writer, "
    "and every operation that writes into a run, refuse a manifest they cannot read (`result_bundle.read_bundle_status`). "
    "Restore `artifact_manifest.json` (Drive keeps a file's earlier versions), then rebuild this page",
}
#: The one step a page names for a run no notebook session re-enters (stranded, or its re-entry refused) whose
#: manifest cannot be read: restoring the record, which re-enters nothing.
RECORD_STEP = (
    "Next: restore `artifact_manifest.json` (Drive keeps a file's earlier versions) so the run's record reads again, "
    "then rebuild this page; no operation writes into this run again either way (below)"
)
#: Where a judged run without a bundle also holds a node trained and not judged: what the step adds.
UNJUDGED_NOTE = "The run holds {nodes} trained and not judged. Judge these nodes before publishing"
#: The ``stance_gate_report.py`` options that roll each probe again, by its label (the values are the stage's own).
_PROBE_OPTIONS = {
    "filtered action": "--filter-actions {values}",
    "constant hold": "--hold-constant",
    "release ablation": "--hold-release-ablation",
    "impulse": "--impulse-probe --impulse-speeds {values}",
    "heading": "--spawn-yaw-offsets {values}",
}
#: The folder name each re-rolled probe goes in, under ``reports/<run path>.probes/<stage dir>/``.
_PROBE_FOLDERS = {
    "filtered action": "filtered",
    "constant hold": "constant",
    "release ablation": "release",
    "impulse": "impulse",
    "heading": "heading",
}
#: The suffix of the folder of ``reports/`` a missing-probe warning names for one's own re-rolled probes
#: (``reports/<run path>.probes/``): no run's report folder, so ``scripts/run_report.py`` never touches it.
PROBES_SUFFIX = ".probes"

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
    ("run", "trunk_run.json", "provenance"),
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
    ("ancestor", "stage_config.json", "ancestor_record"),
    ("ancestor", "task_fingerprint.json", "ancestor_record"),
    ("ancestor", "plant_identity.json", "ancestor_record"),
    # Stage level.  config.save_stage_config (train_base.train, and scripts/widen_checkpoint for a widened root).
    ("stage", "stage_config.json", "config"),
    ("stage", "plant_identity.json", "fingerprint"),
    ("stage", "task_fingerprint.json", "fingerprint"),
    # harnesses/freeze_recovery_gate: a frozen-null gate's resolution, frozen before the node trains.
    ("stage", "gate_resolution.json", "config"),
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
    ("stage", "hold_panel_selected.csv", "evidence"),
    ("stage", "hold_heading_panel_selected.csv", "evidence"),
    ("stage", "command_tracking_panel_selected.csv", "evidence"),
    ("stage", "evaluation_selected.csv", "evidence"),
    ("stage", "evaluation_final.csv", "evidence"),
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
    ("stage", "evaluations.npz", "ledger"),
    ("stage", "diagnostics.npz", "ledger"),
    ("stage", "diagnostics.prior_*.npz", "ledger"),
    ("stage", "gate_progress.npz", "ledger"),
    ("stage", "eval_episodes.csv", "ledger"),
    ("stage", "eval_robot_health.csv", "ledger"),
    ("stage", "eval_robot_joints.csv", "ledger"),
    ("stage", "eval_robot_parts.csv", "ledger"),
    ("stage", "eval_robot_power.csv", "ledger"),
    ("stage", "robot_calibration.json", "report_only"),
    ("stage", "robot_hardware.json", "report_only"),
    ("stage", "robot_rating_profile.json", "report_only"),
    ("stage", "train_episodes.csv", "ledger"),
    ("stage", "policy_probe.npz", "ledger"),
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
    ("stage", f"{stage_layout.FIGURES_DIRNAME}/{stage_layout.TRAINING_HISTORY_DIRNAME}/*", "training_history"),
    ("stage", f"{stage_layout.FIGURES_DIRNAME}/*", "figure"),
    ("stage", f"{stage_layout.REPLAYS_DIRNAME}/*.mp4", "replay"),
    ("stage", f"{stage_layout.REPLAYS_DIRNAME}/*.csv", "replay"),
    # Before stage_layout, the same artifacts sat in the stage root (stage_layout.iter_replay_files reads them).
    ("stage", "*.mp4", "replay"),
    ("stage", "*_stance.csv", "replay"),
    ("stage", "*.png", "figure"),
)

#: The certification reports, by the gate kinds that write them (their text forms are read, never the JSON): the
#: six-heading hold certificate, the hold gates v1 and v2, and a locomote stage's command_tracking/v1 report (D-D61).
CERTIFICATE_REPORTS = ("hold_heading_report.txt", "hold_gate_report.txt", "command_tracking_report.txt")
#: A family line of the command-tracking report's text form (``command_tracking_report.render_command_tracking_report``):
#: ``cruise     18 / 20   successful (0.900); survived 20; ...``.
_FAMILY_LINE = re.compile(r"\S+\s+\d+ / \d+\s+successful\b")
#: The text report each hold probe's writer leaves in the stage directory, by the label
#: ``stage_artifacts.declared_stance_probes`` names it with (stance_report.write_action_filter_sweep,
#: write_constant_hold_probe, write_constant_hold_ablation, write_impulse_probe, write_heading_probe).
PROBE_REPORTS = {
    "filtered action": "hold_gate_probe_filtered.txt",
    "constant hold": "hold_gate_probe_constant.txt",
    "release ablation": "hold_gate_probe_release.txt",
    "impulse": "hold_gate_probe_impulse.txt",
    "heading": "hold_heading_probe.txt",
}
#: Output directories and retired sweeps may contain a collected_results.csv of their own.
_NOT_RUN_TREES = frozenset({REPORTS_DIRNAME, STAGES_DIRNAME, PUBLICATION_DIRNAME, "sweeps", "zero_action_baselines"})
_SWEEP_DIR = re.compile(r"stage\d+_.+_\d{8}_\d{6}")
#: A stage directory a reader recognises by its contents (the Drive summary notebook's ``_is_run_dir`` rule).
_STAGE_MARKERS = ("stage_config.json", "evaluations.npz", "stage_summary.txt", GATE_VERDICT_FILENAME)
_EVALUATION_CSVS = ("evaluation_selected.csv", "evaluation_final.csv")
_TIMESTAMP = re.compile(r"(\d{8})_(\d{6})")
#: How many paths a warning names before it counts the rest, and how many gate failures a report lists.
_NAMED = 5
_FAILURES = 8


@lru_cache(maxsize=16)
def _manifest_of(model_id: "ModelId | None") -> "StageManifest | None":
    """The model's stage manifest, or ``None`` for no model or one without a manifest (read once per model)."""
    if model_id is None:
        return None
    try:
        return load_stage_manifest(model_id)
    except (StageManifestError, OSError, ValueError):
        return None


@lru_cache(maxsize=256)
def _stage_id(name: str, model_id: "ModelId | None" = None) -> "str | None":
    """The stage id a run-directory child named *name* holds, in any layout generation, or ``None``.

    ``stage_manifest.stage_ref_from_dirname`` recognises the name: with the
    model's manifest, any id it declares; then, as without one, the reserved
    ids, so a node the manifest no longer declares still reads as its stage:
    the hunt's ``behavior`` (legacy stage 3), which decision D-D59 removed
    from every manifest, and which the runs that trained it keep as
    ``03_behavior/``, ``04_behavior/``, ``stage3/`` or ``behavior/``.
    """
    manifest = _manifest_of(model_id)
    ref = None
    if manifest is not None:
        try:
            ref = _stage_ref_from_dirname(name, model_id=model_id)
        except StageManifestError:
            ref = None
    if ref is None:
        ref = _stage_ref_from_dirname(name)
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


def _role_in(scope: str, relative: str) -> str:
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
    if len(parts) == 1:
        return None, _role_in("run", parts[0])
    if len(parts) == 2 and parts[0] == PUBLICATION_DIRNAME:
        role = _role_in("run", parts[1])
        return None, role if role == "bundle" else UNCLASSIFIED
    if len(parts) >= 4 and parts[0] == STAGES_DIRNAME:
        stage_id = _stage_id(parts[1], model_id)
        if stage_id is None:
            return None, UNCLASSIFIED
        if parts[2] == CHECKPOINTS_DIRNAME:
            return stage_id, _role_in("stage", "/".join(("models", *parts[3:])))
        if parts[2] in (CONFIG_DIRNAME, EVALUATION_DIRNAME, TRAINING_DIRNAME):
            return stage_id, _role_in("stage", "/".join(parts[3:]))
        return stage_id, UNCLASSIFIED
    if parts[0] == ANCESTORS_DIRNAME and len(parts) == 3:
        return parts[1], _role_in("ancestor", parts[2])
    if parts[0] == REPORTS_DIRNAME and len(parts) >= 3:
        # Generated files may describe a stage but never stand in for its evidence.
        stage_id = _stage_id(parts[1], model_id)
        role = _role_in("stage", "/".join(parts[2:]))
        if stage_id and role in {"figure", "training_history", "replay", "media_status"}:
            return stage_id, role
        return None, UNCLASSIFIED
    stage_id = _stage_id(parts[0], model_id)
    if stage_id is None:
        return None, UNCLASSIFIED
    return stage_id, _role_in("stage", "/".join(parts[1:]))


def is_run_dir(path: "str | Path") -> bool:
    """Whether *path* is a run directory, of any layout generation.

    A run holds ``provenance.json`` (every notebook run, once the training
    session opens it), ``artifact_manifest.json`` or ``collected_results.csv``, or a
    child named like a stage directory (``NN_<stage_id>``, ``stage<N>`` or a
    bare reserved id) that holds a stage's records, as the Drive summary
    notebook recognises a run from before result bundles.  A child named with
    a retired stage id counts too (decision D-D82 (5)), so such a run is
    listed, with :func:`build_run_index`'s warning saying why that folder
    does not resolve, rather than dropped.
    """
    root = Path(path)
    if not root.is_dir():
        return False
    if any(
        (root / name).is_file() for name in (DEFAULT_PROVENANCE_NAME, DEFAULT_MANIFEST_NAME, "collected_results.csv")
    ):
        return True
    try:
        children = sorted(root.iterdir())
    except OSError:
        return False
    # The name first: it costs no filesystem call (Drive FUSE).
    return any(
        (_stage_ref_from_dirname(child.name) is not None or retired_stage_dir_message(child.name) is not None)
        and child.is_dir()
        and (any((child / name).exists() for name in _STAGE_MARKERS) or (child / "models").is_dir())
        for child in children
    )


def model_dir_of(run_dir: "str | Path") -> Path:
    """The model directory a run lies in, by the layout: ``<model>/<tree>/<run_id>`` or ``<model>/<run>``.

    The run's parent when it is no run tree of the notebook (``<algo>``,
    ``<algo>_screen`` or ``<algo>_quick_test`` for PPO or SAC): a flat run
    from before 2026-03-31, or a command-line curriculum run.  The path is
    resolved first, so a relative or ``.`` path reads the directories it
    lands in; nothing is read.
    """
    run = Path(run_dir).resolve()
    return run.parent.parent if run.parent.name in RUN_TREES else run.parent


def report_dir_for(run_dir: "str | Path", model_dir: "str | Path") -> Path:
    """Resolve the report folder for either layout, including unreadable legacy records."""
    run, model = Path(run_dir).resolve(), Path(model_dir).resolve()
    return RunLayout(run, read_json_object(run / DEFAULT_PROVENANCE_NAME) or {}).report_path(model).parent


def discover_runs(model_dir: "str | Path", *, max_depth: int = 1, strict: bool = False) -> list[Path]:
    """Find flat and nested runs in path order, stopping at each run's root.

    The model index visits the model and its immediate trees. The Drive
    reader can also search historical runs filed under extra directories.
    Skip archived sweeps and generated outputs even if they contain CSVs.
    In strict mode an unreadable tree stops the scan before a partial
    listing can replace the Drive table.
    """
    root = Path(model_dir)
    if not root.is_dir():
        return []
    runs: list[Path] = []

    def visit(parent: Path, depth: int) -> None:
        try:
            children = sorted(parent.iterdir())
        except OSError:
            if strict or depth == 0:
                raise
            return
        # In a managed tree even a name like "reports" can be a run ID.
        managed = depth == 1 and parent.name in RUN_TREES
        for entry in children:
            if entry.name.startswith(".") or not entry.is_dir():
                continue
            if not managed and (entry.name in _NOT_RUN_TREES or _SWEEP_DIR.fullmatch(entry.name)):
                continue
            if is_run_dir(entry):
                runs.append(entry)
            elif depth < max_depth:
                visit(entry, depth + 1)

    visit(root, 0)
    return runs


def _model_id_of(
    run_dir: Path, model_dir: "Path | None", provenance: "Mapping[str, Any] | None", warnings: list[str]
) -> "ModelId | None":
    """The model *provenance* (the run's ``provenance.json``) names, else the one its model directory's path names."""
    if provenance is not None:
        try:
            return ModelId.from_record(provenance)
        except ValueError as exc:
            warnings.append(f"provenance.json names no model: {exc}")
    directory = model_dir if model_dir is not None else model_dir_of(run_dir)
    try:
        return ModelId(directory.parent.name, directory.name)
    except ValueError:
        return None


def _stage_dirs(run_dir: Path, model_id: "ModelId | None") -> list[tuple[str, Path]]:
    """``(stage id, directory)`` for every child of *run_dir* named like a stage directory, in name order."""
    try:
        children = sorted(run_dir.iterdir())
    except OSError:
        return []
    found = []
    for child in children:
        if child.name == ANCESTORS_DIRNAME:
            continue
        stage_id = _stage_id(child.name, model_id)
        if stage_id is not None and child.is_dir():
            found.append((stage_id, child))
    return found


def _holds_checkpoint(stage_dir: Path) -> bool:
    models = StageLayout(stage_dir).checkpoints
    try:
        names = [path.name for path in models.iterdir() if path.is_file()] if models.is_dir() else []
    except OSError:
        return False
    return any(_role_in("stage", f"models/{name}") == "checkpoint" for name in names)


def _state(layout: RunLayout, stage_dirs: Sequence[tuple[str, Path]], warnings: list[str]) -> "tuple[str, str | None]":
    """The run's state and the status its manifest records (``None`` without one)."""
    run_dir = layout.run_dir
    try:
        status = read_bundle_status(run_dir, layout=layout)
    except ResultBundleError as exc:
        warnings.append(_without_run_path(exc, run_dir.resolve()))
        return BUNDLE_UNREADABLE, None
    if status is not None:
        return status, status
    directories = [directory for _, directory in stage_dirs]
    if any(stage_file(directory, GATE_VERDICT_FILENAME).is_file() for directory in directories):
        return JUDGED_NO_BUNDLE, None
    if any(stage_file(directory, name).is_file() for directory in directories for name in _EVALUATION_CSVS):
        return POST_TRAINING_CUT, None
    if any(_holds_checkpoint(directory) for directory in directories):
        return TRAINING_CUT, None
    return EMPTY, None


def _unjudged(nodes: Sequence[Mapping[str, Any]], own: Mapping[str, Path]) -> list[dict[str, str]]:
    """The run's own nodes trained and not judged: ``{"id", "dir", "state"}``, the state their directory reads as.

    A node of the model's manifest that the run holds as a stage directory
    of its own (no ``ancestors/`` record stands for it) without a
    ``gate_verdict.json``, holding an evaluation CSV
    (:data:`POST_TRAINING_CUT`) or a checkpoint (:data:`TRAINING_CUT`).  The
    publisher refuses a run while a node of its chain is not judged, so
    the step that judges such a node comes first.
    """
    found = []
    for node in nodes:
        directory = own.get(node["id"])
        if directory is None or node["dir"] is None or node["retired"] or node["verdict"] != "not judged":
            continue
        if any(stage_file(directory, name).is_file() for name in _EVALUATION_CSVS):
            found.append({"id": node["id"], "dir": directory.name, "state": POST_TRAINING_CUT})
        elif _holds_checkpoint(directory):
            found.append({"id": node["id"], "dir": directory.name, "state": TRAINING_CUT})
    return found


def run_state(run_dir: "str | Path") -> str:
    """The state of the run at *run_dir*: one of :data:`RUN_STATES` (the module docstring has the rules)."""
    run = Path(run_dir).resolve()
    provenance = read_json_object(run / DEFAULT_PROVENANCE_NAME)
    layout = RunLayout(run, provenance or {})
    return _state(layout, _stage_dirs(layout.stages_dir, _model_id_of(run, None, provenance, [])), [])[0]


def _layout(stage_dirs: Sequence[tuple[str, Path]]) -> str:
    """The generation of the run's stage directories: one of the ``LAYOUT_*`` names, :data:`LAYOUT_NONE` without one.

    ``NN_<stage_id>`` from 2026-08-20 (``stage_manifest.stage_dirname``),
    ``stage<N>`` before, and a bare reserved id (``hold/``) for the
    generation ``stage_manifest.stage_ref_from_dirname`` also reads.  Where
    the run sits (a tree, or the model directory) is its ``tree``.
    """
    names = [directory.name for _, directory in stage_dirs]
    if any(_NN_DIRNAME.fullmatch(name) for name in names):
        return LAYOUT_NN
    if any(_STAGE_N_DIRNAME.fullmatch(name) for name in names):
        return LAYOUT_STAGE_N
    return LAYOUT_BARE if names else LAYOUT_NONE


def _started(provenance: "Mapping[str, Any] | None", run_dir: Path) -> "str | None":
    """When the run started: its provenance's ``captured_at``, else the timestamp its directory's name carries."""
    captured = provenance.get("captured_at") if provenance is not None else None
    if isinstance(captured, str) and captured:
        return captured
    match = _TIMESTAMP.search(run_dir.name)
    if match is None:
        return None
    day, time = match.groups()
    return f"{day[:4]}-{day[4:6]}-{day[6:]}T{time[:2]}:{time[2:4]}:{time[4:]}"


#: Every field of a recorded plant identity (``plant_contract.PlantIdentity.to_dict``) but its schema and model, each
#: with where the committed generated plant manifest holds the current value: ``(field, layer, key)``, ``layer``
#: ``None`` for the model's entry itself.
_IDENTITY_FIELDS = (
    ("model_path", None, "model_path"),
    ("physics_revision", "physics", "revision"),
    ("policy_interface_revision", "policy_interface", "revision"),
    ("visual_revision", "visual", "revision"),
    ("source_closure_sha256", "source", "closure_sha256"),
    ("policy_interface_sha256", "policy_interface", "sha256"),
    ("physics_sha256", "physics", "sha256"),
    ("visual_sha256", "visual", "sha256"),
    ("nq", "physics", "nq"),
    ("nv", "physics", "nv"),
    ("nu", "physics", "nu"),
    ("observation_dim", "policy_interface", "observation_dim"),
    ("action_dim", "policy_interface", "action_dim"),
)
#: The fields besides the model a checkpoint must share with the current plant to load
#: (``plant_contract.PlantIdentity.compatibility_errors``): no change to the plant's appearance or source files alone
#: moves one.
_COMPATIBILITY_FIELDS = (
    "physics_revision",
    "physics_sha256",
    "nq",
    "nv",
    "nu",
    "policy_interface_revision",
    "policy_interface_sha256",
    "observation_dim",
    "action_dim",
)
#: A key a recorded identity lacks, told apart from one it records as ``None`` (the training session compares dicts).
_ABSENT = object()


@lru_cache(maxsize=16)
def _committed_plant(model_id: "ModelId | None") -> "Mapping[str, Any] | None":
    """The model's entry in the committed generated plant manifest, read once per process; ``None`` when unknown.

    ``configs/plant_manifest.generated.json`` (else the copy bundled with the
    package), which the plant-contract check keeps equal to the code: the
    current plant, read without building an environment.
    """
    if model_id is None:
        return None
    try:
        from ..plant_contract.errors import PlantContractError

        # The reader the plant contract checks the file with (no public form exists).
        from ..plant_contract.versions import _generated_plants, _load_generated_manifest
    except ImportError:  # the plant contract's dependencies (MuJoCo) are not installed: the plant is unknown
        return None
    try:
        return _generated_plants(_load_generated_manifest()).get(model_id)
    except PlantContractError:
        return None


def _run_plant(
    run_dir: Path, provenance: "Mapping[str, Any] | None", stage_dirs: Sequence[tuple[str, Path]]
) -> "Mapping[str, Any] | None":
    """The plant identity the run recorded, or ``None`` when no record names one.

    Its ``provenance.json``'s (the training session's, which a later session must
    match), else its ``plant_identity.json`` (the bundle writer's, or the
    command-line curriculum's), else the first stage directory's
    ``plant_identity.json`` (``config.save_stage_config``).
    """
    recorded = provenance.get("plant_identity") if provenance is not None else None
    if isinstance(recorded, Mapping):
        return recorded
    for directory in (run_dir, *(stage_dir for _, stage_dir in stage_dirs)):
        identity = read_json_object(stage_file(directory, "plant_identity.json"))
        if identity is not None:
            return identity
    return None


def current_plant_record(model_id: "ModelId | None") -> "dict[str, Any] | None":
    """The plant identity a new run of *model_id* records, as a mapping; ``None`` when the current plant is unknown.

    What the training session writes into a new run's ``provenance.json``
    (``plant_contract.current_plant_identity(model_id).to_dict()``), read
    from the committed generated plant manifest (:func:`_committed_plant`)
    without building an environment.  ``None`` too where the plant contract
    cannot be imported (its dependencies, MuJoCo among them, are not
    installed), so a report then claims nothing about the plant.
    """
    committed = _committed_plant(model_id)
    if committed is None or model_id is None:
        return None
    try:
        from ..plant_contract.constants import PLANT_IDENTITY_SCHEMA
    except ImportError:  # the plant contract's package imports MuJoCo
        return None
    record: dict[str, Any] = {"schema": PLANT_IDENTITY_SCHEMA, **model_id.record()}
    for field, layer, key in _IDENTITY_FIELDS:
        block = committed if layer is None else committed.get(layer)
        record[field] = block.get(key) if isinstance(block, Mapping) else None
    return record


def plant_drift(recorded: "Mapping[str, Any] | None", model_id: "ModelId | None") -> "str | None":
    """Why checkpoints trained on the plant *recorded* names load on no current plant of *model_id*; ``None`` if they do.

    ``None`` too when the current plant cannot be read (the generated plant
    manifest, or the plant contract itself: :func:`current_plant_record`),
    so nothing is claimed either way.  The fields are the ones
    ``plant_contract.PlantIdentity.compatibility_errors`` compares, read from
    the committed manifest: every checkpoint written before decision D-D59
    differs (``configs/plant_versions.toml``, note 24: all seven plants moved
    and every checkpoint of every model is stranded once).
    """
    current = current_plant_record(model_id)
    if current is None or model_id is None:
        return None
    if not isinstance(recorded, Mapping):
        return (
            "no record of the run names the plant it trained on, and a checkpoint without a plant identity loads "
            "nowhere that certifies"
        )
    if recorded.get("schema") != current["schema"]:
        return f"its plant identity is of schema {recorded.get('schema')!r}, not {current['schema']!r}"
    named = (recorded.get("species"), recorded.get("embodiment"))
    if named != (model_id.species, model_id.embodiment):
        return f"its plant identity names the model {named[0]}/{named[1]}"
    differences = [
        f"{field} differs" if field.endswith("sha256") else f"{field} {recorded.get(field)} (now {current[field]})"
        for field in _COMPATIBILITY_FIELDS
        if recorded.get(field) != current[field]
    ]
    if not differences:
        return None
    return "it was trained on another plant of the model: " + ", ".join(differences)


def reentry_drift(recorded: "Mapping[str, Any] | None", model_id: "ModelId | None") -> "str | None":
    """Why a notebook session refuses to re-enter a run whose ``provenance.json`` records the plant *recorded*, though
    its checkpoints still load on the current plant of *model_id*; ``None`` when nothing refuses it so.

    The training session records the current plant's whole identity
    (:func:`current_plant_record`), and
    ``result_bundle.initialize_result_bundle`` refuses an existing run whose
    ``provenance.json`` records any other.  A change to the plant's
    appearance or source files alone (its visual revision and digest, its
    source-closure digest, its model path) moves none of the fields a
    checkpoint depends on (:func:`plant_drift`), and still refuses the run.
    ``None`` for a stranded run (:func:`plant_drift` says why), for a run
    whose ``provenance.json`` records no plant, and when the current plant
    cannot be read.
    """
    current = current_plant_record(model_id)
    if current is None or not isinstance(recorded, Mapping) or plant_drift(recorded, model_id) is not None:
        return None
    differing = [
        field
        for field in dict.fromkeys([*current, *recorded])
        if recorded.get(field, _ABSENT) != current.get(field, _ABSENT)
    ]
    if not differing:
        return None
    return (
        f"its `{DEFAULT_PROVENANCE_NAME}` records the plant with another {_listed(differing)} than the current plant "
        "of the model"
    )


def _key_id(key: Any, manifest: "StageManifest | None") -> str:
    """A serialized stage key (``"1"``, ``"recover"``) as its stage id."""
    text = str(key)
    if manifest is not None:
        try:
            return manifest.by_legacy_number(int(text)).id if text.isdigit() else manifest.resolve(text).id
        except (StageManifestError, KeyError, ValueError):
            pass
    return LEGACY_STAGE_IDS.get(int(text), text) if text.isdigit() else text


def _read_text(path: Path, warnings: list[str], what: str) -> "str | None":
    try:
        return path.read_text(encoding="utf-8")
    except (OSError, ValueError) as exc:
        warnings.append(f"{what} cannot be read: {exc}")
        return None


def _certificate_line(text: str) -> str:
    """The certificate's verdict and headline statistic, from its text form: ``GATE: PASS; seeds clean ...``.

    A command-tracking report's headline is each family's success count, up to its first ``;``.
    """
    lines = [line.strip() for line in text.splitlines()]
    gate = [line for line in lines if line.startswith("GATE: ")]
    verdict = gate[-1] if gate else "no GATE line"
    families = [" ".join(line.split(";", 1)[0].split()) for line in lines if _FAMILY_LINE.match(line)]
    if families:
        return f"{verdict}; {', '.join(families)}"
    for prefix in ("seeds clean at every heading", "clean episodes", "mean_unsupported_duty"):
        headline = next((line for line in lines if line.startswith(prefix)), None)
        if headline is not None:
            return f"{verdict}; {' '.join(headline.split())}"
    return verdict


def _probe_line(text: str) -> str:
    """A probe's banner, its first sentence: what it modified (its tables are in the file)."""
    words: list[str] = []
    for line in (line.strip() for line in text.splitlines()):
        if not line:
            if words:
                break
            continue
        words.append(line)
        if line.endswith((".", ":")):
            break
    first = " ".join(words)
    return first if len(first) <= 200 else first[:197] + "..."


def _cached(cache: "dict[Path, Mapping[str, Any] | None] | None", path: Path) -> "Mapping[str, Any] | None":
    """The JSON object at *path* (``file_io.read_json_object``), read once per :func:`_run_summary` through *cache*."""
    if cache is None:
        return read_json_object(path)
    if path not in cache:
        cache[path] = read_json_object(path)
    return cache[path]


def _recorded_curriculum(
    stage_dir: Path, cache: "dict[Path, Mapping[str, Any] | None] | None" = None
) -> "Mapping[str, Any] | None":
    """The ``[curriculum]`` block the stage's ``stage_config.json`` records (read once per stage), or ``None``."""
    record = _cached(cache, stage_file(stage_dir, "stage_config.json")) or {}
    block = record.get("curriculum", record.get("curriculum_kwargs"))
    return block if isinstance(block, Mapping) else None


def _declared_probes(curriculum: "Mapping[str, Any] | None") -> tuple[str, ...]:
    """The probes a recorded ``[curriculum]`` block declares (``stage_artifacts.declared_stance_probes``)."""
    from .stage_artifacts import declared_stance_probes

    return declared_stance_probes(curriculum) if curriculum is not None else ()


def _relative_to_run(path_text: Any, stage_dir: Path, run_dir: Path) -> "tuple[str | None, Path | None]":
    """A path a verdict records (stage-directory-relative or absolute) as shown run-relative, and as found here."""
    if not isinstance(path_text, str) or not path_text:
        return None, None
    path = Path(path_text)
    here = path if path.is_absolute() else stage_dir / path
    try:
        shown = here.resolve().relative_to(run_dir.resolve()).as_posix()
    except ValueError:
        shown = str(path)
    return shown, here


def _blank_node(stage_id: str, directory: "str | None", verdict: str) -> dict[str, Any]:
    return {
        "id": stage_id,
        "dir": directory,
        "verdict": verdict,
        "passed": None,
        "gate_kind": None,
        "judged_by": None,
        "handoff": None,
        "normalization": None,
        "failures": [],
        "reused_from": None,
        "own_dir": None,
        "own_verdict": None,
        "certificate": None,
        "probes": [],
        "missing_probes": [],
        "probe_note": None,
        "retired": False,
    }


def _without_run_path(error: Exception, run_dir: Path) -> str:
    """*error*'s message with the run directory's absolute path dropped, so each path it names reads run-relative."""
    return str(error).replace(f"{run_dir}{os.sep}", "")


def _renamed_names_warning(stage_dir: Path, curriculum: "Mapping[str, Any] | None") -> "str | None":
    """The one warning explaining what *stage_dir* holds under a name decision D-D82 renamed, or None.

    Its files named before the third change (R3), found by name, then each renamed key of *curriculum* (the block
    its ``stage_config.json`` records; None for a kept stage directory, whose record this warning does not
    consult), in ``gate_schema.renamed_record_notes``'s words.  Reads no file, so an own and a kept stage directory
    share it.
    """
    layout = StageLayout(stage_dir)
    notes = renamed_record_notes([name for name in RENAMED_ARTIFACT_NAMES if layout.file(name).is_file()], curriculum)
    if not notes:
        return None
    return (
        f"{stage_dir.name}/ was written before decision D-D82 renamed the hold report files and [curriculum] keys "
        "(its third change, R3), so nothing in it is read under an old name: "
        + "; ".join(f"{stage_dir.name}/{note}" for note in notes)
    )


def _own_node(
    stage_id: str,
    stage_dir: Path,
    run_dir: Path,
    warnings: list[str],
    *,
    detail: bool = True,
    rerun: "Mapping[str, Any] | None" = None,
    cache: "dict[Path, Mapping[str, Any] | None] | None" = None,
    stranded: bool = False,
) -> dict[str, Any]:
    """A node trained in this run, from its stage directory; without *detail*, from ``gate_verdict.json`` alone.

    *rerun* is what a missing-probe warning's command names (:func:`_probe_commands`); *cache* keeps the records
    read (:func:`_cached`), the verdict as ``read_gate_verdict`` gave it.  A *stranded* run's warnings advise no
    re-judging or re-rolling: its checkpoints load on no current plant (:func:`plant_drift`).
    """
    curriculum = _recorded_curriculum(stage_dir, cache) if detail else None
    recorded_kind = curriculum.get("gate_kind") if curriculum is not None else None
    node = _blank_node(stage_id, stage_dir.name, "not judged")
    node["gate_kind"] = str(recorded_kind) if recorded_kind is not None else None
    try:
        verdict = read_gate_verdict(stage_dir)
    except ResultBundleError as exc:
        warnings.append(
            f"{_without_run_path(exc, run_dir)}: the node reads as not judged here, and nothing can reuse it"
            + (
                " (the run is stranded besides)"
                if stranded
                else "; re-judge the stage, e.g. `python -m environments.shared.scripts.backfill_gate_verdict "
                f"<run>/{stage_dir.relative_to(run_dir).as_posix()} --force` (it refuses a run whose bundle is complete)"
            )
        )
        verdict = None
        node["verdict"] = "unreadable"
    if cache is not None:
        cache[stage_file(stage_dir, GATE_VERDICT_FILENAME)] = verdict
    if verdict is not None:
        node.update(
            verdict="PASS" if verdict["passed"] else "FAIL",
            passed=verdict["passed"],
            gate_kind=verdict.get("gate_kind") or node["gate_kind"],
            judged_by=verdict.get("judged_by"),
            failures=[str(failure) for failure in verdict.get("failures") or ()],
        )
        for field in ("checkpoint", "normalization"):
            shown, here = _relative_to_run(verdict.get(field), stage_dir, run_dir)
            node["handoff" if field == "checkpoint" else "normalization"] = shown
            if detail and here is not None and not here.is_file():
                warnings.append(
                    f"{stage_dir.name}/{GATE_VERDICT_FILENAME} names its {field} {shown}, which no longer exists "
                    "(the verdict is bound to that file"
                    + ("" if stranded else ": re-judge the stage before reusing it")
                    + ")"
                )
    if not detail:
        return node
    renamed = _renamed_names_warning(stage_dir, curriculum)
    if renamed is not None:
        warnings.append(renamed)
    evaluation = StageLayout(stage_dir).evaluation
    for name in CERTIFICATE_REPORTS:
        path = evaluation / name
        if path.is_file():
            text = _read_text(path, warnings, path.relative_to(run_dir).as_posix())
            node["certificate"] = {
                "path": path.relative_to(run_dir).as_posix(),
                "line": _certificate_line(text) if text is not None else "unreadable",
            }
            break
    for label, name in PROBE_REPORTS.items():
        path = evaluation / name
        if path.is_file():
            text = _read_text(path, warnings, path.relative_to(run_dir).as_posix())
            node["probes"].append(
                {
                    "label": label,
                    "path": path.relative_to(run_dir).as_posix(),
                    "line": _probe_line(text) if text else "",
                }
            )
    if node["certificate"] is not None:
        _expect_probes(node, stage_dir, curriculum, warnings, None if stranded else rerun, stranded=stranded)
    return node


def _probe_values(label: str, curriculum: Mapping[str, Any]) -> str:
    """The stage's own values for a probe's ``stance_gate_report.py`` option, comma-separated."""
    from .stage_artifacts import _probe_cutoffs, _probe_offsets, _probe_speeds

    if label == "filtered action":
        values = _probe_cutoffs(curriculum.get("hold_probe_filter_hz"), warn=False)
    elif label == "impulse":
        values = _probe_speeds(curriculum.get("hold_probe_impulse_speeds"), warn=False)
    elif label == "heading":
        values = _probe_offsets(curriculum.get("hold_probe_spawn_yaw_deg"), warn=False)
    else:
        return ""
    return ",".join(f"{value:g}" for value in values)


def _probe_commands(
    node: Mapping[str, Any], labels: Sequence[str], curriculum: Mapping[str, Any], rerun: Mapping[str, Any]
) -> list[str]:
    """One ``stance_gate_report.py`` command per probe in *labels*, on the stage's handoff pair, written outside the run.

    Paths start at ``<model>``, the model directory; ``--out-dir`` is a folder of
    ``reports/<run path>.probes/`` (:data:`PROBES_SUFFIX`), which ``run_report`` never touches.
    """
    model_id: "ModelId | None" = rerun.get("model_id")
    run_path = rerun["run_path"]
    stage = rerun.get("stage")
    model = (
        f"--species {model_id.species} --embodiment {model_id.embodiment}" if model_id else "--species S --embodiment E"
    )
    pair = " ".join(
        f"--{option} <model>/{run_path}/{path}" if path else f"--{option} <{option}>"
        for option, path in (("model", node["handoff"]), ("vecnorm", node["normalization"]))
    )
    commands = []
    for label in labels:
        values = _probe_values(label, curriculum)
        # The script filters at one cutoff per call: the stage's sweep is one call per cutoff.
        runs = [(f"{_PROBE_FOLDERS[label]}_{value}hz", value) for value in values.split(",")]
        if label != "filtered action" or not values:
            runs = [(_PROBE_FOLDERS[label], values)]
        for folder, value in runs:
            options = _PROBE_OPTIONS[label].format(values=value)
            out_dir = f"<model>/{REPORTS_DIRNAME}/{run_path}{PROBES_SUFFIX}/{node['dir']}/{folder}"
            commands.append(
                f"`python -m environments.shared.scripts.stance_gate_report {model}"
                + (f" --stage {stage}" if stage is not None else "")
                + f" {pair} {options} --out-dir {out_dir}`"
            )
    return commands


def _listed(items: Sequence[str], last: str = "and") -> str:
    """``a``, ``a and b``, ``a, b and c``."""
    return items[0] if len(items) == 1 else f"{', '.join(items[:-1])} {last} {items[-1]}"


def _expect_probes(
    node: dict[str, Any],
    stage_dir: Path,
    curriculum: "Mapping[str, Any] | None",
    warnings: list[str],
    rerun: "Mapping[str, Any] | None" = None,
    *,
    stranded: bool = False,
) -> None:
    """The declared probes a hold stage holding a certificate lacks, by what judged it.

    Only ``generate_stage_artifacts`` rolls the probes, last
    (``stage_artifacts._run_stance_probes``), so they are expected only on a
    stage its verdict says it judged: one warning names every probe it lacks,
    with a command per probe that rolls it again outside the run.  The
    command-line curriculum's judge writes the certificate and rolls none: a
    note, not a warning.  A stage with no verdict, or one another tool
    judged, expects nothing.  A *stranded* stage's warning names no command:
    its checkpoint loads on no current plant.
    """
    from .stage_artifacts import GATE_VERDICT_JUDGED_BY

    declared = _declared_probes(curriculum)
    judged_by = node["judged_by"]
    if judged_by == GATE_VERDICT_JUDGED_BY:
        present = {probe["label"] for probe in node["probes"]}
        node["missing_probes"] = missing = [label for label in declared if label not in present]
        if not missing:
            return
        warning = (
            f"{stage_dir.name}: its stage_config.json declares the {_listed(missing)} "
            f"probe{'s' if len(missing) > 1 else ''}, and it holds no "
            f"{_listed([PROBE_REPORTS[label] for label in missing], 'or')}. The probes run last, each on its own, so "
            "a runtime lost during them, or a probe that failed, leaves its report out, and nothing writes into the "
            "stage directory again, so this warning stays"
        )
        if stranded:
            warning += (
                ". Its checkpoint is stranded with the run (it loads on no current plant), so they cannot be rolled "
                "again on this checkout"
            )
        elif rerun is not None and curriculum is not None:
            model_id = rerun.get("model_id")
            where = (
                f"LOG_BASE/{model_id.species}/{model_id.embodiment}" if model_id else "LOG_BASE/<species>/<embodiment>"
            )
            warning += (
                f". To roll one again as report-only output of your own, outside the run (`<model>` is {where}; the "
                "script scores the checkout's stage file with its own episode counts): "
                + "; ".join(_probe_commands(node, missing, curriculum, rerun))
                + " (a folder per call: each call also writes its own certification report beside the probe)"
            )
        warnings.append(warning)
    elif declared and isinstance(judged_by, str) and judged_by.startswith(_COMMAND_LINE_JUDGED_BY):
        node["probe_note"] = (
            f"its stage_config.json declares the {', '.join(declared)} probe(s), and the command-line curriculum "
            f"that judged it ({judged_by}) rolls no probe"
        )


def _trunk_report_path(source_run: str) -> str:
    """The trunk run's path under its model directory, by the layout: ``<tree>/<run_id>``, or ``<run>`` for a run
    directly in the model directory (a command-line ``curriculum_<timestamp>`` run, or a flat one)."""
    source = Path(source_run)
    return "/".join(source.parts[-2:]) if source.parent.name in RUN_TREES else source.name


def _trunk_file(value: str, source_run: Any, run_dir: Path) -> "tuple[Path | None, Path | None]":
    """Where a trunk file an ancestor record names is on this machine, and the sibling path tried.

    As recorded, else at the same place below the trunk run beside this run
    (``ancestors._resolve_source_run_dir``'s rule, for a run read where it
    was not written: Drive for desktop, a renamed or shared logs folder);
    ``None`` first when neither exists.
    """
    recorded = Path(value)
    if recorded.is_file():
        return recorded, None
    if not isinstance(source_run, str) or not source_run:
        return None, None
    source = Path(source_run)
    try:
        below = recorded.relative_to(source)
    except ValueError:
        return None, None
    sibling = run_dir.parent / source.name / below
    return (sibling if sibling.is_file() else None), sibling


def _reused_node(
    stage_id: str, record_dir: Path, run_dir: Path, warnings: list[str], *, detail: bool = True, stranded: bool = False
) -> dict[str, Any]:
    """A node reused from another run, from its ``ancestors/<stage_id>/`` record; without *detail*, from its name.

    A *stranded* run's warning about a trunk file not on this machine advises nothing: nothing reuses the node.
    """
    node = _blank_node(stage_id, None, "reused")
    if not detail:
        return node
    record = read_json_object(record_dir / ANCESTOR_RECORD_NAME)
    where = f"{ANCESTORS_DIRNAME}/{stage_id}"
    if record is None:
        warnings.append(f"{where}/{ANCESTOR_RECORD_NAME} is missing or cannot be read")
        return node
    copied = read_json_object(record_dir / GATE_VERDICT_FILENAME) or {}
    passed = copied.get("passed")
    node["passed"] = passed if isinstance(passed, bool) else None
    node["gate_kind"] = copied.get("gate_kind")
    source_run = record.get("source_run_dir")
    source_stage = record.get("source_stage_dir")
    recorded_handoff = record.get("handoff")
    handoff: Mapping[str, Any] = recorded_handoff if isinstance(recorded_handoff, Mapping) else {}
    node["reused_from"] = {
        "run_id": record.get("parent_run_id"),
        "run": _trunk_report_path(source_run) if isinstance(source_run, str) and source_run else None,
        "stage_dir": Path(source_stage).name if isinstance(source_stage, str) and source_stage else None,
        "source_run_dir": source_run if isinstance(source_run, str) else None,
    }
    node["handoff"] = handoff.get("model_path")
    for field in ("model_path", "normalization_path"):
        value = handoff.get(field)
        if not isinstance(value, str) or not value:
            continue
        found, sibling = _trunk_file(value, source_run, run_dir)
        if found is None:
            beside = f" nor at {sibling}, in the trunk run beside this run" if sibling is not None else ""
            warnings.append(
                f"{where}/{ANCESTOR_RECORD_NAME} names the trunk's {field} {value}, which is neither there{beside}: "
                + (
                    "the trunk run is not on this machine (the node is stranded with the run, so nothing reuses it "
                    "in any case)"
                    if stranded
                    else "the trunk run is not on this machine, so the reuse cannot be checked here and a run trunked "
                    "from this one cannot reuse the node here (read the run where its trunk run is)"
                )
            )
    return node


def _nodes(
    run_dir: Path,
    model_id: "ModelId | None",
    stage_dirs: Sequence[tuple[str, Path]],
    warnings: list[str],
    *,
    detail: bool = True,
    rerun: "Mapping[str, Any] | None" = None,
    cache: "dict[Path, Mapping[str, Any] | None] | None" = None,
    stranded: bool = False,
) -> list[dict[str, Any]]:
    """The run's nodes in the manifest's order: its own stages and the ones reused from a trunk.

    An ``ancestors/<stage_id>/`` record stands for its node, as the bundle
    writer reads it (``result_bundle.load_ancestor_records``): a stage
    directory of the run for the same node is named as kept but not
    published (``own_dir``, with its verdict), and nothing else is read
    from it: a hold file it holds under a name decision D-D82 renamed is
    explained from its name alone (:func:`_renamed_names_warning`; the
    keys its ``stage_config.json`` records go unread).  Without *detail*
    a reused node is known by its record's name alone.  A node whose id
    the model's manifest no longer declares (the hunt's ``behavior``,
    decision D-D59) comes after the declared ones, as
    ``retired``.  A record named with a retired stage id is no node: it is
    one warning saying why it does not resolve (decision D-D82 (5)).
    """
    own = dict(stage_dirs)
    records: dict[str, Path] = {}
    ancestors = run_dir / ANCESTORS_DIRNAME
    if ancestors.is_dir():
        try:
            records = {path.name: path for path in sorted(ancestors.iterdir()) if path.is_dir()}
        except OSError as exc:
            warnings.append(f"{ANCESTORS_DIRNAME}/ cannot be listed: {exc}")
    for name in list(records):
        note = retired_stage_dir_message(name, within=ANCESTORS_DIRNAME)
        if note is not None:
            warnings.append(note)
            del records[name]
    manifest = _manifest_of(model_id)
    order = [entry.id for entry in manifest.stages] if manifest is not None else []
    ids = [stage_id for stage_id in order if stage_id in own or stage_id in records]
    ids += [stage_id for stage_id in [*own, *records] if stage_id not in ids]
    nodes = []
    for stage_id in dict.fromkeys(ids):
        if stage_id in records:
            node = _reused_node(stage_id, records[stage_id], run_dir, warnings, detail=detail, stranded=stranded)
            if stage_id in own:
                node["own_dir"] = own[stage_id].name
                kept = _cached(cache, stage_file(own[stage_id], GATE_VERDICT_FILENAME)) if detail else None
                passed = kept.get("passed") if kept is not None else None
                node["own_verdict"] = ("PASS" if passed else "FAIL") if isinstance(passed, bool) else None
                # Explained from its old-named files alone: the warning does not consult its stage_config.json.
                renamed = _renamed_names_warning(own[stage_id], None) if detail else None
                if renamed is not None:
                    warnings.append(renamed)
            nodes.append(node)
        else:
            stage = None
            if rerun is not None and manifest is not None:
                try:
                    reference = manifest.resolve(stage_id).reference
                    stage = reference if isinstance(reference, int) else None
                except (StageManifestError, KeyError, ValueError):
                    stage = None
            nodes.append(
                _own_node(
                    stage_id,
                    own[stage_id],
                    run_dir,
                    warnings,
                    detail=detail,
                    rerun={**rerun, "stage": stage} if rerun is not None else None,
                    cache=cache,
                    stranded=stranded,
                )
            )
        nodes[-1]["retired"] = manifest is not None and stage_id not in order
    return nodes


def _exclusion(
    run_dir: Path, provenance: "Mapping[str, Any] | None", cache: "dict[Path, Mapping[str, Any] | None]"
) -> "str | None":
    """Why the run never counts (``run_exclusions.excluded_run_reason``'s answer), from the records read once.

    Rule (a) on its ``provenance.json``, then rules (b) to (d) on each
    immediate subdirectory's ``stage_config.json`` and ``gate_verdict.json``
    (``run_exclusions.excluded_stage_records_reason``), each read through
    *cache*.
    """
    if provenance is not None:
        reason = excluded_commit_reason(provenance.get("repository_commit"))
        if reason is not None:
            return f"{DEFAULT_PROVENANCE_NAME}: {reason}"
    layout = RunLayout(run_dir, provenance or {})
    try:
        children = sorted(child for child in layout.stages_dir.iterdir() if child.is_dir())
    except OSError:
        return None
    for child in children:
        if layout.is_report_tree(child):
            continue
        config = _cached(cache, stage_file(child, "stage_config.json"))
        reason = excluded_stage_records_reason(
            child.name, config, _cached(cache, stage_file(child, GATE_VERDICT_FILENAME))
        )
        if reason is not None:
            return reason
    return None


def _deliverables(provenance: "Mapping[str, Any] | None", manifest: "StageManifest | None") -> list[dict[str, Any]]:
    """The deliverables the bundle writer recorded in ``provenance.json`` (empty before the first bundle)."""
    recorded = provenance.get("deliverables") if provenance is not None else None
    if not isinstance(recorded, Mapping):
        return []
    rows = []
    for key, record in recorded.items():
        if not isinstance(record, Mapping):
            continue
        recorded_replication = record.get("replication")
        replication: Mapping[str, Any] = recorded_replication if isinstance(recorded_replication, Mapping) else {}
        rows.append(
            {
                "key": str(key),
                "id": _key_id(key, manifest),
                "certified": record.get("certified") is True,
                "provisional": record.get("provisional") is True,
                "replicates": replication.get("count"),
                "certification_seeds": record.get("certification_seeds"),
                "handoff": record.get("model_path"),
            }
        )
    return rows


def _run_summary(run_dir: Path, model_dir: Path, *, detail: bool = True) -> dict[str, Any]:
    """Everything a report reads about a run, from its small records only; without *detail*, what an index row reads.

    Without *detail* (:func:`build_model_index`), each stage is read from
    its ``gate_verdict.json`` alone and a reused node from its record's
    name: no ``stage_config.json``, certificate, probe, ``ancestor.json`` or
    ``trunk_run.json``, and no handoff path is checked, so ``warnings`` is
    not the report's.  Deliverables count as certified only behind a sealed
    bundle (``complete``, ``partial`` or ``failed``): a save that stopped
    before its manifest leaves them recorded in ``provenance.json`` alone.
    """
    provenance = read_json_object(run_dir / DEFAULT_PROVENANCE_NAME)
    layout = RunLayout(run_dir, provenance or {})
    with layout.reading_stages():
        return _summarize(layout, model_dir, provenance, detail=detail)


def _summarize(
    layout: RunLayout, model_dir: Path, provenance: Mapping[str, Any] | None, *, detail: bool
) -> dict[str, Any]:
    run_dir = layout.run_dir
    warnings: list[str] = []
    if provenance is None and (run_dir / DEFAULT_PROVENANCE_NAME).exists():
        warnings.append(f"{DEFAULT_PROVENANCE_NAME} cannot be read, or holds no JSON object")
    model_id = _model_id_of(run_dir, model_dir, provenance, warnings)
    manifest = _manifest_of(model_id)
    stage_dirs = _stage_dirs(layout.stages_dir, model_id)
    state, status = _state(layout, stage_dirs, warnings)
    relative = run_dir.resolve().relative_to(model_dir.resolve())
    rerun = {"model_id": model_id, "run_path": relative.as_posix()} if detail else None
    cache: dict[Path, Mapping[str, Any] | None] = {}
    run_plant = _run_plant(run_dir, provenance, stage_dirs)
    holds = bool(stage_dirs) or (run_dir / ANCESTORS_DIRNAME).is_dir()
    stranded = plant_drift(run_plant, model_id) if run_plant is not None or holds else None
    provenance_plant = provenance.get("plant_identity") if provenance is not None else None
    reentry = reentry_drift(provenance_plant, model_id) if isinstance(provenance_plant, Mapping) else None
    if detail and model_id is not None and current_plant_record(model_id) is None:
        warnings.append(
            f"the current plant of {model_id} cannot be read (configs/plant_manifest.generated.json), so this page "
            "does not say whether the run's checkpoints still load"
        )
    nodes = _nodes(
        run_dir,
        model_id,
        stage_dirs,
        warnings,
        detail=detail,
        rerun=rerun,
        cache=cache,
        stranded=stranded is not None,
    )
    unjudged = _unjudged(nodes, dict(stage_dirs)) if detail and state == JUDGED_NO_BUNDLE else []
    # The run's own published stages whose figure or replay step did not finish, for the Next line (_next_step); a
    # stage directory an ancestors/ record stands for is not published, and the repair step skips it.
    not_published = {node["own_dir"] for node in nodes if node.get("own_dir")}
    judged_by = {node["dir"]: node.get("judged_by") for node in nodes if node.get("dir")}
    media_gaps = (
        {path.name: _media_gaps_in(layout.stage_reports(path), judged_by.get(path.name)) for _, path in stage_dirs}
        if detail
        else {}
    )
    unfinished_media = [
        name
        for name, gaps in media_gaps.items()
        if name not in not_published and any(outcome in UNFINISHED_MEDIA_STATUSES for outcome, _ in gaps)
    ]
    deliverables = _deliverables(provenance, manifest)
    sealed = status is not None
    primary_key = provenance.get("primary_deliverable") if provenance is not None else None
    target_key = provenance.get("target_deliverable") if provenance is not None else None
    primary = next((row for row in deliverables if row["key"] == str(primary_key)), None) if sealed else None
    certified = [row for row in deliverables if row["certified"]] if sealed else []
    passed = [node for node in nodes if node["dir"] is not None and node["passed"] is True]
    handoff = primary["handoff"] if primary is not None else None
    if handoff is None and passed:
        handoff = passed[-1]["handoff"]
    kind = run_kind_of(run_dir, provenance=provenance or {}) if relative.parent.parts else None
    excluded = run_placement_error(run_dir, provenance=provenance or {})
    if excluded:
        warnings.append(excluded)
    elif kind == "certify":
        excluded = _exclusion(run_dir, provenance, cache)
    trunk = None
    if detail and (run_dir / TRUNK_RECORD_NAME).exists():
        from ..result_bundle import read_trunk_record

        try:
            trunk = read_trunk_record(run_dir)
        except ResultBundleError as exc:
            warnings.append(f"{TRUNK_RECORD_NAME}: {exc}")
    return {
        "run_id": run_dir.name,
        "provenance_run_id": provenance.get("run_id") if provenance is not None else None,
        "path": relative.as_posix(),
        "tree": relative.parent.as_posix() if relative.parent.parts else "",
        "kind": kind,
        "excluded": excluded,
        "provenance": provenance is not None,
        "layout": _layout(stage_dirs),
        "model": model_id.record() if model_id is not None else None,
        "state": state,
        "stranded": stranded,
        "reentry_refused": reentry,
        "provenance_plant": isinstance(provenance_plant, Mapping),
        "unjudged": unjudged,
        "unfinished_media": unfinished_media,
        "media_gaps": media_gaps,
        "uses_run_reports": layout.uses_run_reports,
        "report_path": layout.report_path(model_dir).relative_to(model_dir).as_posix(),
        "manifest_path": (layout.publication_dir / DEFAULT_MANIFEST_NAME).relative_to(run_dir).as_posix(),
        "uses_stages": layout.uses_stages,
        "manifest_status": status,
        "started": _started(provenance, run_dir),
        "target": _key_id(target_key, manifest) if target_key is not None else None,
        "trunk": trunk,
        "nodes": nodes,
        "deliverables": deliverables,
        "certified": [row["id"] for row in certified],
        "passed": [node["id"] for node in passed],
        "provisional": any(row["provisional"] for row in certified) if certified else None,
        "replicates": primary["replicates"] if primary is not None else None,
        "handoff": handoff,
        "warnings": warnings,
    }


def _listing(run_dir: Path, warnings: list[str], *, uses_run_reports: bool) -> dict[str, int]:
    """Every file under *run_dir* (run-relative POSIX path -> size), skipping the manifest's litter."""
    files: dict[str, int] = {}

    def failed(error: OSError) -> None:
        warnings.append(f"cannot list {error.filename}: {error.strerror}")

    for directory, _subdirectories, names in os.walk(run_dir, onerror=failed):
        for name in names:
            path = Path(directory) / name
            # Never index the index, its companion page, or an interrupted refresh.
            if (
                uses_run_reports
                and path.parent == run_dir / REPORTS_DIRNAME
                and (
                    name in {SUMMARY_FILENAME, INDEX_JSON_FILENAME} or (name.startswith(".") and name.endswith(".tmp"))
                )
            ):
                continue
            if _is_ignored_litter(path, run_dir):
                continue
            try:
                files[path.relative_to(run_dir).as_posix()] = path.stat().st_size
            except OSError as exc:
                warnings.append(f"cannot read the size of {path.relative_to(run_dir).as_posix()}: {exc}")
    return dict(sorted(files.items()))


def _manifest_entries(manifest_path: Path, warnings: list[str]) -> "dict[str, Mapping[str, Any]] | None":
    """The manifest's entries by path (through ``file_io.read_json_object``), or ``None`` with a warning."""
    manifest = read_json_object(manifest_path)
    files = manifest.get("files") if manifest is not None else None
    if not isinstance(files, list):
        warnings.append(f"{DEFAULT_MANIFEST_NAME} records no file list; its files are listed without digests")
        return None
    return {str(entry["path"]): entry for entry in files if isinstance(entry, Mapping) and "path" in entry}


def _named(paths: Sequence[str]) -> str:
    shown = ", ".join(paths[:_NAMED])
    return shown + (f" and {len(paths) - _NAMED} more" if len(paths) > _NAMED else "")


def build_run_index(run_dir: "str | Path", *, model_dir: "str | Path | None" = None) -> dict[str, Any]:
    """Every file of the run at *run_dir*, with its stage, role, size and digest, and the run's summary.

    *model_dir* defaults to :func:`model_dir_of`.  A file the run's
    ``artifact_manifest.json`` lists takes its ``size`` and ``sha256`` from
    it (``hash_source`` ``"manifest"``); any other file (a run without a
    manifest, or a file written after the last bundle) its size from the
    listing, ``sha256`` ``None`` and ``hash_source`` ``"none"``.  Nothing is
    hashed.  ``warnings`` names unclassified files, files the manifest lists
    that no longer exist or changed size, declared probes a stage lacks, the
    handoff checkpoint and normalization a verdict or an ancestor record
    names that no longer exist, a stage's figure or replay step its
    ``media_status.json`` shows unfinished, and records that cannot be read; a folder
    or ``ancestors/`` record named with a retired stage id is one warning
    saying why it does not resolve (``stage_manifest.retired_stage_dir_message``,
    decision D-D82 (5)), a folder's files left out of the unclassified one.
    A hold file named before decision D-D82's third change is listed under
    ``renamed`` and explained once per stage, never read.
    Schema :data:`RUN_INDEX_SCHEMA`.
    """
    run = Path(run_dir).resolve()
    model = Path(model_dir).resolve() if model_dir is not None else model_dir_of(run)
    summary = _run_summary(run, model)
    warnings = summary["warnings"]
    model_id = ModelId.from_record(summary["model"]) if summary["model"] is not None else None
    listed = _listing(run, warnings, uses_run_reports=summary["uses_run_reports"])
    manifest = (
        _manifest_entries(run / summary["manifest_path"], warnings) if summary["manifest_status"] is not None else None
    )
    entries = []
    for path, size in listed.items():
        stage, role = classify(path, model_id=model_id)
        recorded = manifest.get(path) if manifest is not None else None
        entry: dict[str, Any] = {"path": path, "stage": stage, "role": role}
        if recorded is not None:
            entry.update(size=recorded.get("size_bytes"), sha256=recorded.get("sha256"), hash_source="manifest")
        else:
            entry.update(size=size, sha256=None, hash_source="none")
        entries.append(entry)
    unclassified = [entry["path"] for entry in entries if entry["role"] == UNCLASSIFIED]
    # A folder named with a retired stage id is explained once, not listed file by file under advice to name its
    # files in ARTIFACT_ROLES (decision D-D82 (5)); its files stay unclassified.
    retired_folders: dict[str, str] = {}
    for path in unclassified:
        parts = PurePosixPath(path).parts
        if len(parts) > 1 and parts[0] not in retired_folders:
            note = retired_stage_dir_message(parts[0])
            if note is not None:
                retired_folders[parts[0]] = note
    warnings.extend(retired_folders.values())
    unclassified = [path for path in unclassified if PurePosixPath(path).parts[0] not in retired_folders]
    if unclassified:
        warnings.append(
            f"{len(unclassified)} file(s) no writer names: {_named(unclassified)} (when a writer does write one, add "
            "its name and the writer to run_index.ARTIFACT_ROLES)"
        )
    # Only the marked layout separates regenerable media from sealed evidence.
    if summary["manifest_status"] == "complete" and not summary["uses_run_reports"]:
        remedy = (
            "the run's bundle is complete, and a complete bundle is immutable, so the media repair step refuses it "
            "and the run keeps the media it has"
        )
    elif summary["stranded"] is not None or summary["reentry_refused"] is not None:
        remedy = CLOSED_RUN_MEDIA_NOTE
    elif summary["state"] == BUNDLE_UNREADABLE:
        remedy = UNREADABLE_BUNDLE_MEDIA_NOTE
    elif summary["uses_run_reports"]:
        remedy = (
            'select `MODE = "repair"` and `RUN_ID = "' + run.name + '"` in the SB3 notebook '
            "to rebuild the missing media under `reports/` without changing the training records"
        )
    else:
        remedy = MEDIA_REPAIR_REMEDY
    own_dirs = {node["own_dir"] for node in summary["nodes"] if node.get("own_dir")}
    for name, gaps in summary["media_gaps"].items():
        prefix = f"{REPORTS_DIRNAME}/{name}" if summary["uses_run_reports"] else name
        record_path = f"{prefix}/{MEDIA_STATUS_FILENAME}"
        where = record_path if record_path in listed else f"{prefix}/"
        for status, line in gaps:
            if name in own_dirs:
                note = NOT_PUBLISHED_MEDIA_NOTE
            elif status in UNFINISHED_MEDIA_STATUSES:
                note = remedy
            else:
                note = WARNED_MEDIA_NOTE
            warnings.append(f"{where}: {line} ({note})")
    if manifest is not None:
        gone = sorted(path for path in manifest if path not in listed and path != DEFAULT_MANIFEST_NAME)
        check = "check the bundle with result_bundle.validate_result_bundle(<run>, require_complete=False)"
        if gone:
            warnings.append(
                f"{DEFAULT_MANIFEST_NAME} lists {len(gone)} file(s) that no longer exist: {_named(gone)} ({check})"
            )
        resized = [
            path for path, size in listed.items() if path in manifest and manifest[path].get("size_bytes") != size
        ]
        if resized:
            warnings.append(
                f"{len(resized)} file(s) changed size since {DEFAULT_MANIFEST_NAME} was written: {_named(resized)} "
                f"({check})"
            )
    return {
        "schema": RUN_INDEX_SCHEMA,
        "run": summary["path"],
        "run_id": summary["provenance_run_id"] or summary["run_id"],
        "model": summary["model"],
        "state": summary["state"],
        "manifest_status": summary["manifest_status"],
        "files": entries,
        "warnings": list(warnings),
        "summary": summary,
    }


def _cell(value: Any) -> str:
    text = "—" if value in (None, "", []) else ", ".join(value) if isinstance(value, list) else str(value)
    return text.replace("|", "\\|").replace("\n", " ")


def _link(text: str, target: "str | Path") -> str:
    destination = Path(target).as_posix() if isinstance(target, Path) else target
    return f"[{text}](<{destination}>)"


def _sentence(text: str) -> str:
    """*text* with its first character upper-cased and the rest as written (``str.capitalize`` lowers the rest)."""
    return text[:1].upper() + text[1:]


def _relative(target: Path, start: "Path | None") -> str:
    if start is None:
        return target.as_posix()
    return Path(os.path.relpath(target, start)).as_posix()


def stage_media_gaps(stage_dir: Path, judged_by: "str | None") -> list[tuple[str, str]]:
    """How a stage's media steps did not finish cleanly: ``(status, line)`` pairs, empty when they did.

    From its ``media_status.json`` (:func:`media_runtime.unfinished_media_entries`)
    when it holds one.  A stage without one that the SB3 notebook judged
    (*judged_by* is ``generate_stage_artifacts``'s) and that holds no figure or
    no replay video is :data:`NO_MEDIA_RECORD`: it was judged before the media
    record existed, or the process ended between its verdict and its first media
    step.  Any other stage without one says nothing: the command-line
    curriculum's judge draws no replays.
    """
    return _media_gaps_in(stage_layout.reports_dir(stage_dir), judged_by)


def _media_gaps_in(directory: Path, judged_by: "str | None") -> list[tuple[str, str]]:
    from .stage_artifacts import GATE_VERDICT_JUDGED_BY

    if judged_by != GATE_VERDICT_JUDGED_BY and not (directory / MEDIA_STATUS_FILENAME).is_file():
        return []
    record = read_media_status_in(directory)
    if record is None and judged_by != GATE_VERDICT_JUDGED_BY:
        return []
    coverage = media_coverage_in(directory, record)
    if record is not None:
        steps = dict(record["steps"])
        for step, status in coverage.items():
            entry = steps.get(step)
            recorded = entry.get("status") if isinstance(entry, dict) else None
            if status in {"missing", "partial"} and status != recorded:
                # A later loss supersedes an earlier success or skipped-pair warning.
                steps[step] = {"status": status, "detail": "published files are missing on disk"}
        return unfinished_media_entries({"steps": steps})
    missing = [name for name, status in coverage.items() if status == "missing"]
    if not missing:
        return []
    return [
        (
            NO_MEDIA_RECORD,
            f"the notebook judged this stage, which holds no {' and no '.join(missing)} and no "
            f"{MEDIA_STATUS_FILENAME}: its media were never drawn here, or the process ended before they were",
        )
    ]


def _next_step(summary: Mapping[str, Any]) -> str:
    """The step that finishes an unfinished run of a notebook tree that a notebook session can re-enter.

    A judged run without a bundle that also holds a node trained and not
    judged (``summary["unjudged"]``) gets that node's step, the chain loop's
    or the resume step's, since the publisher refuses it until the node is
    judged; any other gets its state's :data:`NEXT_STEPS` entry.  A judged
    run without a bundle whose figures or replays did not finish somewhere
    (``summary["unfinished_media"]``) is sent to the media repair step first
    (:data:`MEDIA_FIRST_STEP`): the step after it can seal the run complete,
    and legacy bundles cannot accept new media after that.
    """
    unjudged = summary["unjudged"]
    if summary["state"] != JUDGED_NO_BUNDLE or not unjudged:
        text = NEXT_STEPS[summary["state"]].format(run_id=summary["run_id"])
    else:
        step = TRAINING_CUT if any(item["state"] == TRAINING_CUT for item in unjudged) else POST_TRAINING_CUT
        nodes = _listed([f"`{item['id']}` (`{item['dir']}/`)" for item in unjudged])
        text = NEXT_STEPS[step].format(run_id=summary["run_id"]) + ". " + UNJUDGED_NOTE.format(nodes=nodes)
    if summary["state"] == JUDGED_NO_BUNDLE and summary.get("unfinished_media"):
        stages = _listed([f"`{name}/`" for name in summary["unfinished_media"]])
        text = MEDIA_FIRST_STEP.format(stages=stages, run_id=summary["run_id"]) + text.removeprefix("Next: ")
    return text


def render_run_report(
    run_dir: "str | Path",
    *,
    model_dir: "str | Path | None" = None,
    report_dir: "str | Path | None" = None,
    index: "Mapping[str, Any] | None" = None,
) -> str:
    """The run's page: its state, a row per node, the certificate and probe lines, its files, its warnings.

    *index* is :func:`build_run_index`'s result (built when omitted).  Links
    are relative to *report_dir*, the folder the page is written to (run-
    relative paths when it is ``None``); a node reused from another run links
    to the trunk run's report in either layout.
    """
    run = Path(run_dir).resolve()
    model = Path(model_dir).resolve() if model_dir is not None else model_dir_of(run)
    built = dict(index) if index is not None else build_run_index(run, model_dir=model)
    summary = built["summary"]
    start = Path(report_dir) if report_dir is not None else None

    def to_run(path: str) -> str:
        return _relative(run / path, start) if start is not None else path

    title = summary["path"]
    try:
        from ..species_names import model_display_name

        display = model_display_name(ModelId.from_record(summary["model"])) if summary["model"] else "unknown model"
    except (ValueError, KeyError):
        display = f"{summary['model']['species']} {summary['model']['embodiment']}" if summary["model"] else "unknown"
    if summary["tree"]:
        kind = {"certify": "certification", "screen": "screen", "quick_test": "quick test"}[summary["kind"]]
        where = f"tree `{summary['tree']}` ({kind})"
    else:
        where = "no tree: in the model directory (a flat run from before 2026-03-31, or a command-line curriculum run)"
    lines = [
        f"# Run {title}",
        "",
        f"{display}; run id `{built['run_id']}`; {where}; layout `{summary['layout']}`"
        + (f"; started {summary['started']}" if summary["started"] else ""),
        "",
        f"**State: {summary['state']}.** {_sentence(STATE_DESCRIPTIONS[summary['state']])}.",
    ]
    # No notebook session re-enters a stranded run, nor one whose provenance.json records another plant identity.
    closed = summary["stranded"] is not None or summary["reentry_refused"] is not None
    if summary["state"] in (TRAINING_CUT, POST_TRAINING_CUT) and summary["layout"] in _OLDER_LAYOUTS:
        lines.append(
            f"Its stage directories (`{summary['layout']}`) are of a layout older than `{GATE_VERDICT_FILENAME}`: "
            "the state says which files the run holds, not that its training was cut off."
        )
    elif summary["state"] == BUNDLE_UNREADABLE:
        lines.append((RECORD_STEP if closed else NEXT_STEPS[BUNDLE_UNREADABLE]) + ".")
    elif summary["state"] in NEXT_STEPS and summary["kind"] is not None and not closed:
        lines.append(_next_step(summary) + ".")
    if summary["stranded"]:
        lines.append(
            f"**Stranded:** {summary['stranded']}. None of its checkpoints loads on the current plant "
            "(`plant_contract.validate_recorded_identity`), so nothing on this checkout trains from, resumes or "
            "reuses them"
            + (
                ", and a notebook session refuses to re-enter the run, whose `provenance.json` records its plant"
                if summary["provenance_plant"]
                else ""
            )
            + ". Every checkpoint written before decision D-D59 is stranded (`configs/plant_versions.toml`, note 24). "
            "The run stays as a record; a new run trains the model again."
        )
    if summary["reentry_refused"]:
        lines.append(
            f"**Re-entry refused:** {summary['reentry_refused']}. A checkpoint depends on none of these fields "
            "(`plant_contract.PlantIdentity.compatibility_errors`), so the run's checkpoints still load on the current "
            "plant and a later run can still reuse its passed nodes (`TRUNK_FROM`, under the reuse rule). But the "
            "training session records the current plant's whole identity and refuses a run whose `provenance.json` records "
            "another (`result_bundle.initialize_result_bundle`), so no notebook session re-enters, resumes or "
            "publishes this run: a new run that trunks from it finishes what it left unfinished."
        )
    if summary["excluded"]:
        lines.append(
            f"**Never counts:** {summary['excluded']} (`environments/shared/run_exclusions.py`): not as certified, "
            "as a seed replicate or as a reusable ancestor, whatever its bundle records."
        )
    if summary["target"] is not None:
        lines.append(f"Target deliverable: `{summary['target']}`.")
    if summary["trunk"] is not None:
        lines.append(f"Trunk run (`{TRUNK_RECORD_NAME}`): `{summary['trunk'] or 'none'}`.")
    lines += [
        "",
        "Built from the run's files by `python -m environments.shared.scripts.run_report`. "
        "Rebuilding this page leaves the training records unchanged.",
        "",
        "## Nodes",
        "",
    ]
    if summary["nodes"]:
        lines += ["| Node | Directory | Verdict | Gate kind | Handoff |", "|---|---|---|---|---|"]
        for node in summary["nodes"]:
            if node["reused_from"] is not None:
                origin = node["reused_from"]
                shown = f"{origin['run'] or origin['run_id'] or 'another run'}/{origin['stage_dir'] or node['id']}"
                if origin["run"] is not None and start is not None:
                    trunk_report = _existing_report(model / origin["run"], model)
                    if trunk_report is not None:
                        shown = _link(shown, _relative(trunk_report, start))
                    else:
                        shown += " (its report is not built yet)"
                handoff = f"reused from {shown}"
                verdict = "reused" + ("" if node["passed"] is None else f" ({'PASS' if node['passed'] else 'FAIL'})")
            else:
                handoff = _cell(node["handoff"])
                verdict = node["verdict"]
            directory = f"{node['own_dir']} (not published)" if node.get("own_dir") else node["dir"]
            if directory and summary["uses_stages"]:
                directory = f"{STAGES_DIRNAME}/{directory}"
            lines.append(
                f"| {_cell(node['id'])} | {_cell(directory)} | {verdict} | {_cell(node['gate_kind'])} | {handoff} |"
            )
        for node in summary["nodes"]:
            if node.get("own_dir"):
                own_verdict = f" (its verdict there: {node['own_verdict']})" if node.get("own_verdict") else ""
                lines += [
                    "",
                    f"`{node['id']}`: `{ANCESTORS_DIRNAME}/{node['id']}/` stands for this node, and the bundle records "
                    f"it as reused. The run's own `{node['own_dir']}/`{own_verdict} stays in the run but is not "
                    "published; this page reads nothing else from it.",
                ]
        for node in summary["nodes"]:
            if node.get("retired"):
                hunt = " (the hunt, removed with every hunt node by decision D-D59)" if node["id"] == "behavior" else ""
                lines += [
                    "",
                    f"`{node['id']}`: the model's stage manifest declares no such node{hunt}, so the run holds it as "
                    "a record: no chain walks or reuses it.",
                ]
        for node in summary["nodes"]:
            failures = node["failures"]
            if not failures:
                continue
            lines += ["", f"`{node['id']}` failed its gate:"] + [f"- {failure}" for failure in failures[:_FAILURES]]
            if len(failures) > _FAILURES:
                lines.append(f"- and {len(failures) - _FAILURES} more ({node['dir']}/{GATE_VERDICT_FILENAME})")
    else:
        lines.append("No stage directory and no `ancestors/` record.")
    reports = [
        (node["id"], "certificate", node["certificate"]) for node in summary["nodes"] if node["certificate"] is not None
    ] + [(node["id"], f"{probe['label']} probe", probe) for node in summary["nodes"] for probe in node["probes"]]
    lines += ["", "## Certificates and probes", ""]
    if reports:
        lines += [
            f"- `{stage}` {what}, {_link(item['path'], to_run(item['path']))}: {item['line']}"
            for stage, what, item in reports
        ]
    else:
        lines.append("None: no stage holds a certificate or probe report.")
    lines += [
        f"- `{node['id']}` probes: none, as expected: {node['probe_note']}."
        for node in summary["nodes"]
        if node["probe_note"]
    ]
    lines += ["", "## Deliverables", ""]
    if summary["deliverables"] and summary["manifest_status"] is None:
        lines += [
            f"Recorded in `{DEFAULT_PROVENANCE_NAME}` by a bundle save that sealed no bundle (the run's "
            f"`{DEFAULT_MANIFEST_NAME}` is missing or cannot be read), so none of these is published:",
            "",
        ]
    if summary["deliverables"] and summary["manifest_status"] is not None and summary["stranded"]:
        lines += [
            "Certified on the plant the run recorded, which is not the current one: a record of what passed then, "
            "not a policy this checkout loads.",
            "",
        ]
    if summary["deliverables"]:
        lines += [
            "| Deliverable | Certified | Provisional | Replicates | Seeds | Handoff |",
            "|---|---|---|---|---|---|",
        ]
        for row in summary["deliverables"]:
            lines.append(
                f"| {_cell(row['id'])} | {'yes' if row['certified'] else 'no'} | "
                f"{'yes' if row['provisional'] else 'no'} | {_cell(row['replicates'])} | "
                f"{_cell(row['certification_seeds'])} | {_cell(row['handoff'])} |"
            )
    else:
        held = {entry["path"] for entry in built["files"]}
        if summary["provenance"]:
            lines.append(
                f"None recorded: the run's `{DEFAULT_PROVENANCE_NAME}` holds no deliverables (no bundle was written)."
            )
        else:
            text = f"None recorded: the run holds no `{DEFAULT_PROVENANCE_NAME}`, so no bundle records deliverables."
            if "collected_results.csv" in held:
                text += " Its `collected_results.csv` holds its stage results, as a run from before result bundles did."
            if "curriculum_results.csv" in held:
                text += " Its `curriculum_results.csv` holds a row per stage (the command-line curriculum writes no bundle)."
            lines.append(text)
    files = built["files"]
    lines += ["", "## Files", ""]
    for heading, roles in (
        ("Figures", ("figure",)),
        ("Training history", ("training_history",)),
        ("Replays", ("replay",)),
    ):
        chosen = [entry["path"] for entry in files if entry["role"] in roles]
        if heading == "Training history":
            chosen = [path for path in chosen if path.endswith(".html")] or chosen
        lines.append(f"**{heading}:** " + (", ".join(_link(path, to_run(path)) for path in chosen) or "none"))
        lines.append("")
    hashed = sum(1 for entry in files if entry["hash_source"] == "manifest")
    later = [entry for entry in files if entry["hash_source"] != "manifest" and entry["path"] != DEFAULT_MANIFEST_NAME]
    if summary["uses_run_reports"]:
        generated = sum(entry["path"].startswith(f"{REPORTS_DIRNAME}/") for entry in files)
        lines.append(
            f"`{INDEX_JSON_FILENAME}` lists {len(files)} files, including {generated} generated files under "
            f"`{REPORTS_DIRNAME}/` outside the manifest. It omits this page and the index itself. "
            f"{hashed} files have digests from `{summary['manifest_path']}`."
        )
    elif hashed:
        lines.append(
            f"`{INDEX_JSON_FILENAME}` beside this page lists the run's {len(files)} files: {hashed} with the size and "
            f"digest `{DEFAULT_MANIFEST_NAME}` records"
            + (", the manifest itself" if later else ", and the manifest itself")
            + (f", and {len(later)} it does not list (written after it), without a digest" if later else "")
            + "; nothing is re-hashed."
        )
    else:
        lines.append(
            f"`{INDEX_JSON_FILENAME}` beside this page lists the run's {len(files)} files with their sizes and no "
            f"digest: the run holds no `{DEFAULT_MANIFEST_NAME}` it can read, and nothing is hashed."
        )
    lines += ["", "## Warnings", ""]
    lines += [f"- {warning}" for warning in built["warnings"]] or ["None."]
    return "\n".join(lines) + "\n"


def _existing_report(run: Path, model_dir: Path) -> Path | None:
    """Find a page for a reused node or a row whose run could not be read."""
    try:
        page = RunLayout(run).report_path(model_dir)
        return page if page.is_file() else None
    except (ValueError, OSError):
        return None


def _row(summary: Mapping[str, Any], model_dir: Path) -> dict[str, Any]:
    page = model_dir / summary["report_path"]
    return {
        "run_id": summary["run_id"],
        "path": summary["path"],
        "tree": summary["tree"],
        "kind": summary["kind"],
        "layout": summary["layout"],
        "state": summary["state"],
        "started": summary["started"],
        "target": summary["target"],
        "certified": summary["certified"],
        "passed": summary["passed"],
        "provisional": summary["provisional"],
        "replicates": summary["replicates"],
        "handoff": summary["handoff"],
        "excluded": summary["excluded"],
        "stranded": summary["stranded"],
        "report": _relative(page, model_dir / REPORTS_DIRNAME) if page.is_file() else None,
    }


def _unreadable_row(run_dir: Path, model_dir: Path, error: Exception) -> dict[str, Any]:
    try:
        relative = run_dir.resolve().relative_to(model_dir.resolve())
    except ValueError:
        try:
            relative = run_dir.relative_to(model_dir)
        except ValueError:
            relative = Path(run_dir.name)
    page = _existing_report(model_dir / relative, model_dir)
    return {
        "run_id": run_dir.name,
        "path": relative.as_posix(),
        "tree": relative.parent.as_posix() if relative.parent.parts else "",
        "kind": None,
        "layout": None,
        "state": UNREADABLE,
        "started": None,
        "target": None,
        "certified": [],
        "passed": [],
        "provisional": None,
        "replicates": None,
        "handoff": None,
        "excluded": None,
        "stranded": None,
        "report": _relative(page, model_dir / REPORTS_DIRNAME) if page is not None else None,
        "error": f"{type(error).__name__}: {error}",
    }


def build_model_index(
    model_dir: "str | Path", *, summaries: "Mapping[str, Mapping[str, Any]] | None" = None
) -> list[dict[str, Any]]:
    """One row per run of the model at *model_dir* (:func:`discover_runs`), grouped by state, newest first.

    Groups follow :data:`INDEX_STATES`; within a group, the run that started
    last comes first (its provenance's ``captured_at``, else the timestamp
    in its name), and a run with no start time after them, by name.
    ``report`` is the run's page relative to ``<model>/reports/``, or
    ``None`` while it has none.  Each run is read without detail (the
    module docstring's cost), except one whose summary *summaries* gives
    already (by its path under *model_dir*: a report just built).  A run
    whose records raise anything unforeseen is a :data:`UNREADABLE` row
    with ``error`` set, never an exception.
    """
    model = Path(model_dir).resolve()
    known = summaries or {}
    rows = []
    for run in discover_runs(model):
        try:
            relative = run.relative_to(model).as_posix()
            summary = known[relative] if relative in known else _run_summary(run, model, detail=False)
            rows.append(_row(summary, model))
        except Exception as exc:  # noqa: BLE001 - one run must never cost the index the others
            rows.append(_unreadable_row(run, model, exc))
    rows.sort(key=lambda row: row["path"])
    rows.sort(key=lambda row: row["started"] or "", reverse=True)
    rows.sort(key=lambda row: (INDEX_STATES.index(row["state"]), row["started"] is None))
    return rows


def _model_record(model: Path) -> "dict[str, str] | None":
    try:
        return ModelId(model.parent.name, model.name).record()
    except ValueError:
        return None


def model_index_document(model_dir: "str | Path", rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """The model's ``reports/index.json``: :data:`MODEL_INDEX_SCHEMA`, the model and its rows."""
    return {
        "schema": MODEL_INDEX_SCHEMA,
        "model": _model_record(Path(model_dir).resolve()),
        "runs": [dict(row) for row in rows],
    }


def render_model_index(model_dir: "str | Path", rows: Sequence[Mapping[str, Any]]) -> str:
    """The model's ``reports/INDEX.md``: a table per state, newest first, each run linked to its report."""
    model = Path(model_dir).resolve()
    try:
        from ..species_names import model_display_name

        title = model_display_name(ModelId(model.parent.name, model.name))
    except (ValueError, KeyError):
        title = model.name
    counts = {state: sum(1 for row in rows if row["state"] == state) for state in INDEX_STATES}
    tally = ", ".join(f"{count} {state}" for state, count in counts.items() if count) or "none"
    lines = [
        f"# Runs of {title}",
        "",
        f"{len(rows)} run(s): {tally}. Built by `python -m environments.shared.scripts.run_report` from the runs under "
        "this model's directory. Each state is defined in "
        "`environments/shared/reporting/run_index.py`.",
    ]
    for state in INDEX_STATES:
        group = [row for row in rows if row["state"] == state]
        if not group:
            continue
        lines += [
            "",
            f"## {state}",
            "",
            "| Run | Tree | State | Certified | Provisional | Replicates | Handoff | Report |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for row in group:
            certified = _cell(row["certified"])
            if not row["certified"] and row["passed"]:
                certified = f"none published (passed: {_cell(row['passed'])})"
            if row.get("excluded"):
                certified += "; never counts (run_exclusions.py)"
            if row.get("stranded"):
                certified += "; stranded (loads on no current plant)"
            provisional = {None: "—", True: "yes", False: "no"}[row["provisional"]]
            report = _link("report", row["report"]) if row["report"] else "not built"
            if row.get("error"):
                report += f"; the index could not read the run: {_cell(row['error'])}"
            lines.append(
                f"| {_cell(row['run_id'])} | {_cell(row['tree'] or '(model directory)')} | {row['state']} | "
                f"{certified} | {provisional} | {_cell(row['replicates'])} | {_cell(row['handoff'])} | {report} |"
            )
    return "\n".join(lines) + "\n"
