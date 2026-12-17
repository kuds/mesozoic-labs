"""Training result reporting utilities.

Provides functions to write human-readable stage and training summaries as
well as machine-readable JSON result files.  These were originally defined
inline in the Colab training notebook and are now shared so that both the
notebook and CLI training scripts can produce consistent output.

The implementation is split across submodules that layer bottom-up; import
from this package rather than from a submodule so callers stay insulated
from that layout:

* :mod:`~environments.shared.reporting.formatting` — value normalisation and
  duration formatting (no intra-package dependencies)
* :mod:`~environments.shared.reporting.gates` — curriculum-gate evaluation
  against recorded evaluation history
* :mod:`~environments.shared.reporting.csv_output` — the canonical
  ``collected_results.csv`` schema, the shared CSV writer, and per-episode
  evaluation evidence
* :mod:`~environments.shared.reporting.text_summaries` — human-readable
  ``stage_summary.txt`` / ``training_summary.txt``
* :mod:`~environments.shared.reporting.summaries` — schema-v3
  ``summary.json`` construction and its provenance block
* :mod:`~environments.shared.reporting.bundles` — idempotent, Drive-portable
  result bundle publication
* :mod:`~environments.shared.reporting.runs_summary` — the Drive summary
  notebook's cross-run table (``runs_summary.csv``), written atomically, and the
  repository's offline-judgement ledger (``results/offline_judgements.csv``) it
  takes rows from
* :mod:`~environments.shared.reporting.stage_layout` — where a stage's
  generated figures and replays live, and the local-staging publish
* :mod:`~environments.shared.reporting.stage_artifacts` — post-training
  stage artifact generation, and the repair of a judged stage whose figures
  or replays went missing (``missing_stage_media``, ``regenerate_stage_media``)
* :mod:`~environments.shared.reporting.media_runtime` — where a stage's
  replays render (a child process with a timeout, run by
  :mod:`~environments.shared.reporting.replay_worker`) and the
  ``media_status.json`` breadcrumbs the media steps leave; used through
  ``stage_artifacts``
* :mod:`~environments.shared.reporting.stance_report` — the
  ``hold_quality/v1`` checkpoint report and its probes, behind
  ``scripts/stance_gate_report.py``; deliberately not re-exported here
  (it imports the species registry at module level), so import it by path
* :mod:`~environments.shared.reporting.hold_requirements` and
  :mod:`~environments.shared.reporting.stage_diagnostics` — notebook
  displays of the configured protocol and the recorded stage results
* :mod:`~environments.shared.reporting.episode_trace` — the per-step,
  per-actuator trace of single episodes of a checkpoint, behind
  ``scripts/episode_trace_report.py``; report-only, and not re-exported
  here for the same reason
* :mod:`~environments.shared.reporting.command_tracking_report` — the
  ``command_tracking/v1`` post-stage report and the handoff chosen by the
  gated statistic; and :mod:`~environments.shared.reporting.command_tracking_trace`
  — the chart episodes' step trace its figures draw (report only).  Neither
  is re-exported here (both roll environments), so import them by path
* :mod:`~environments.shared.reporting.training_history` — a stage's training
  history read back from its ledgers and drawn as pages of graphs, behind
  ``scripts/plot_training_history.py`` and drawn into each stage's
  ``figures/training_history/`` by ``generate_stage_artifacts``; report only,
  and not re-exported here either (it draws with matplotlib), so import it by
  path
* :mod:`~environments.shared.reporting.run_index` — what a run holds, read
  back without touching it: each file's role, the run's state, its report
  page and the per-model run index, behind ``scripts/run_report.py``, which
  writes new run pages in ``<run>/reports/`` and the model index in ``<model>/reports/``.
  See ``run_layout.RunLayout`` for the layout selected by each run.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from . import stage_layout
from .bundles import save_result_bundle
from .csv_output import (
    CSV_METRIC_COLUMNS,
    build_results_csv_rows,
    save_evaluation_episodes,
    save_results_csv,
    write_results_csv,
)
from .formatting import format_duration, format_duration_hms, parse_optional_bool
from .gates import evaluate_recorded_gate, evaluate_stage_gate
from .runs_summary import (
    OFFLINE_JUDGEMENT_COLUMNS,
    OFFLINE_JUDGEMENTS_PATH,
    OfflineJudgementError,
    load_offline_judgements,
    merge_runs_summary,
    source_counts,
    write_runs_summary,
)
from .summaries import build_result_summary, save_results_json
from .text_summaries import write_stage_summary, write_training_summary

# These modules load the optional training stack. Keep the public names
# visible to type checkers, and resolve them only on first use at runtime.
if TYPE_CHECKING:
    from .handoff_choice import stance_certificate_episodes
    from .hold_requirements import render_hold_requirements
    from .stage_artifacts import (
        StageConfigMismatchError,
        build_stage_results_from_eval_data,
        evaluate_stage_checkpoints,
        generate_stage_artifacts,
        missing_stage_media,
        regenerate_stage_media,
    )
    from .stage_diagnostics import print_stage_diagnostics
else:
    from typing import Any

    from .._lazy_exports import resolve_export

    _DEFERRED: dict[str, tuple[str, ...]] = {
        "handoff_choice": ("stance_certificate_episodes",),
        "hold_requirements": ("render_hold_requirements",),
        "stage_artifacts": (
            "StageConfigMismatchError",
            "build_stage_results_from_eval_data",
            "evaluate_stage_checkpoints",
            "generate_stage_artifacts",
            "missing_stage_media",
            "regenerate_stage_media",
        ),
        "stage_diagnostics": ("print_stage_diagnostics",),
    }

    def __getattr__(name: str) -> Any:
        return resolve_export(globals(), _DEFERRED, name)

    def __dir__() -> list[str]:
        return sorted(set(globals()).union(_DEFERRED, __all__))


__all__ = [
    "CSV_METRIC_COLUMNS",
    "OFFLINE_JUDGEMENTS_PATH",
    "OFFLINE_JUDGEMENT_COLUMNS",
    "OfflineJudgementError",
    "StageConfigMismatchError",
    "build_result_summary",
    "build_results_csv_rows",
    "build_stage_results_from_eval_data",
    "evaluate_recorded_gate",
    "evaluate_stage_checkpoints",
    "evaluate_stage_gate",
    "format_duration",
    "format_duration_hms",
    "generate_stage_artifacts",
    "load_offline_judgements",
    "merge_runs_summary",
    "missing_stage_media",
    "parse_optional_bool",
    "print_stage_diagnostics",
    "regenerate_stage_media",
    "render_hold_requirements",
    "save_evaluation_episodes",
    "save_result_bundle",
    "save_results_csv",
    "save_results_json",
    "source_counts",
    "stance_certificate_episodes",
    "stage_layout",
    "write_results_csv",
    "write_runs_summary",
    "write_stage_summary",
    "write_training_summary",
]
