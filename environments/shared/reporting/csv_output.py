"""CSV result writers.

Holds the canonical ``collected_results.csv`` schema plus the single shared
CSV writer used by the result bundle, CLI curriculum training and the Drive
summary, and the per-episode evaluation-evidence writer."""

from __future__ import annotations

import csv as _csv
import io
import logging
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

from ..curriculum.command_tracking_gate import COMMAND_TRACKING_GATE_KIND, WALK_PROFILE
from ..curriculum.stance_gate_v2 import STANCE_GATE_V2_KIND
from ..curriculum.stance_heading_gate import STANCE_HEADING_GATE_KIND
from ..model_id import ModelId
from ..run_layout import RunLayout, stage_file
from .formatting import _optional_metric, parse_optional_bool

logger = logging.getLogger(__name__)


def command_tracking_columns(curriculum: Mapping[str, Any], results: Mapping[str, Any]) -> dict[str, Any]:
    """The results-CSV columns a ``command_tracking/v1`` row adds (decision D-D61), and only such a row.

    The profile, the certifying bars (which may differ from those recorded
    during training in ``curriculum_*`` columns), each judged family's
    episode and success counts and bounds as the post-stage judgement
    re-derived them (the ``command_*`` stage-result keys,
    ``command_tracking_report.COMMAND_TRACKING_STAGE_RESULT_KEYS``), and the
    handoff name the panel scored.  A walk-profile row carries the cruise and stand
    families, a follow-profile row its one family and the paired reference bound.
    """
    profile = curriculum.get("profile")
    row: dict[str, Any] = {
        "command_profile": profile if isinstance(profile, str) else "",
        "command_n_episodes": _optional_metric(results.get("command_n_episodes")),
    }
    if profile == WALK_PROFILE:
        row.update(
            {
                "cruise_success_lcb_threshold": curriculum.get("min_cruise_success_lcb", ""),
                "cruise_survival_lcb_threshold": curriculum.get("min_cruise_survival_lcb", ""),
                "stand_success_fraction_threshold": curriculum.get("min_stand_success_fraction", ""),
                "command_cruise_episodes": _optional_metric(results.get("command_cruise_episodes")),
                "command_cruise_successes": _optional_metric(results.get("command_cruise_successes")),
                "command_cruise_success_lcb": _optional_metric(results.get("command_cruise_success_lcb"), digits=4),
                "command_cruise_survival_lcb": _optional_metric(results.get("command_cruise_survival_lcb"), digits=4),
                "command_stand_episodes": _optional_metric(results.get("command_stand_episodes")),
                "command_stand_successes": _optional_metric(results.get("command_stand_successes")),
                "command_stand_success_fraction": _optional_metric(
                    results.get("command_stand_success_fraction"), digits=4
                ),
                "command_stand_falls": _optional_metric(results.get("command_stand_falls")),
            }
        )
    else:
        row.update(
            {
                "follow_success_lcb_threshold": curriculum.get("min_follow_success_lcb", ""),
                "follow_survival_lcb_threshold": curriculum.get("min_follow_survival_lcb", ""),
                "command_follow_episodes": _optional_metric(results.get("command_follow_episodes")),
                "command_follow_successes": _optional_metric(results.get("command_follow_successes")),
                "command_follow_success_lcb": _optional_metric(results.get("command_follow_success_lcb"), digits=4),
                "command_follow_survival_lcb": _optional_metric(results.get("command_follow_survival_lcb"), digits=4),
                "command_paired_delta_lcb": _optional_metric(results.get("command_paired_delta_lcb"), digits=4),
            }
        )
    selected = results.get("command_handoff_selected")
    row["command_handoff_selected"] = selected if isinstance(selected, str) else ""
    return row


# Canonical metric column order for collected_results.csv.
# ``write_results_csv`` (and so ``save_results_csv``, which the result
# bundle calls) orders its metric columns by this list, so that all CSVs
# share a consistent schema.
CSV_METRIC_COLUMNS: list[str] = [
    "best_mean_reward",
    "best_mean_episode_length",
    "last_mean_reward",
    "last_mean_episode_length",
    "mean_forward_vel",
    "std_forward_vel",
    "mean_distance_traveled",
    "mean_success_rate",
    "training_duration_seconds",
    "reward_threshold",
    "ep_length_threshold",
    "forward_vel_threshold",
    "gate_kind",
    "gate_evaluable",
    "stage_passed",
    "gate_reason",
    "quality_score",
    "quality_rank",
]


def _compute_fieldnames(
    rows: list[dict[str, Any]],
    fixed_columns: list[str] | None = None,
) -> list[str]:
    """Derive ordered fieldnames from *rows*.

    Column order: *fixed_columns* → hyperparameter columns (sorted) →
    ``CSV_METRIC_COLUMNS`` → ``eval_*`` columns (sorted).

    Any key in a row dict that is not in *fixed_columns*,
    ``CSV_METRIC_COLUMNS``, or prefixed with ``eval_`` is treated as a
    hyperparameter column.
    """
    if fixed_columns is None:
        fixed_columns = []
    eval_cols: list[str] = sorted({k for row in rows for k in row if isinstance(k, str) and k.startswith("eval_")})
    all_known = set(fixed_columns) | set(CSV_METRIC_COLUMNS) | set(eval_cols)
    hparam_cols: list[str] = sorted({k for row in rows for k in row if isinstance(k, str) and k not in all_known})
    return fixed_columns + hparam_cols + CSV_METRIC_COLUMNS + eval_cols


def _csv_text(fieldnames: list[str], rows: Sequence[Mapping[str, Any]], *, header: bool = True) -> str:
    """The text a ``csv.DictWriter`` (``extrasaction="ignore"``) writes for *rows* to a file opened ``newline=""``."""
    buffer = io.StringIO(newline="")
    writer = _csv.DictWriter(buffer, fieldnames=fieldnames, extrasaction="ignore")
    if header:
        writer.writeheader()
    writer.writerows(rows)
    return buffer.getvalue()


def write_results_csv(
    rows: list[dict[str, Any]],
    path: str | Path,
    *,
    fixed_columns: list[str] | None = None,
    append: bool = False,
) -> Path:
    """Write (or append) result rows to a CSV file.

    This is the single shared CSV writer used by the result bundle
    (``save_results_csv``), CLI curriculum training
    (``config.append_stage_result_csv``) and the Drive summary.  All callers
    build a flat row dict with prefixed hyperparameter keys (``ppo_*``,
    ``env_*``, …), canonical metric keys from :data:`CSV_METRIC_COLUMNS`,
    and optional ``eval_*`` quality-metric keys, then delegate the actual
    file I/O to this function.

    Args:
        rows: Flat result dicts (one per trial/stage).
        path: Output CSV path, local or on a mounted filesystem.  A
            ``gs://`` URI raises ``ValueError``: Cloud Storage upload was
            retired with GCS artifact upload (D-D17).
        fixed_columns: Column names that appear first in the header, in
            the order given.  Remaining non-metric, non-eval keys are
            treated as hyperparameter columns and sorted alphabetically.
            When *None*, all non-metric/non-eval keys are sorted.
        append: When *True*, rows are appended to an existing file.  If
            the file does not yet exist it is created with a header.  If
            new keys appear that were not in the original header the file
            is rewritten with the expanded column set.

    Every write publishes the whole file with
    :func:`~environments.shared.file_io.atomic_write_text` (an append reads
    the file and rewrites it with the new rows after the old bytes), so a
    reclaim mid-write leaves the previous file whole rather than a truncated
    one that a later bundle save would hash; the bytes are those the plain
    writes produced (UTF-8).

    Returns:
        Path to the written CSV file.
    """
    path_str = str(path)
    if path_str.startswith("gs://"):
        raise ValueError(
            f"write_results_csv writes local files only, not {path_str!r}: "
            "GCS upload was retired (D-D17); write to a local or mounted path"
        )

    if not rows:
        if not append:
            logger.warning("No result rows to write — skipping CSV")
        return Path(path_str)

    from ..file_io import atomic_write_text

    # ── Append mode ────────────────────────────────────────────────────
    if append:
        local_path = Path(path_str)
        local_path.parent.mkdir(parents=True, exist_ok=True)

        if not local_path.exists():
            text = _csv_text(_compute_fieldnames(rows, fixed_columns), rows)
        else:
            with open(local_path, "r", newline="", encoding="utf-8") as f:
                existing_text = f.read()
            reader = _csv.DictReader(io.StringIO(existing_text, newline=""))
            existing_fieldnames: list[str] = [k for k in (reader.fieldnames or []) if isinstance(k, str)]
            existing_rows = [{k: v for k, v in row.items() if isinstance(k, str)} for row in reader]

            new_keys = [k for row in rows for k in row if isinstance(k, str) and k not in existing_fieldnames]
            if new_keys or not existing_fieldnames:
                # Rewrite with canonical column ordering so new keys land
                # in the correct position.
                all_rows = existing_rows + list(rows)
                text = _csv_text(_compute_fieldnames(all_rows, fixed_columns), all_rows)
            else:
                # Ensure the existing bytes end on a line boundary before
                # appending so a file lacking a trailing newline never joins
                # the first new row onto the last existing cell.
                prefix = existing_text
                if prefix and not prefix.endswith(("\n", "\r")):
                    prefix += "\r\n" if "\r\n" in prefix else "\n"
                text = prefix + _csv_text(existing_fieldnames, rows, header=False)
        atomic_write_text(local_path, text, newline="")

        logger.info("Results CSV updated: %s", local_path)
        return local_path

    # ── Batch mode ─────────────────────────────────────────────────────
    local_path = Path(path_str)
    atomic_write_text(local_path, _csv_text(_compute_fieldnames(rows, fixed_columns), rows), newline="")

    logger.info("Results CSV written to: %s", path_str)
    return Path(path_str)


def build_results_csv_rows(
    stage_results_list: Sequence[Mapping[str, Any]],
    stage_configs: "Mapping[int | str, Mapping[str, Any]]",
    model_id: ModelId,
    algorithm: str,
    seed: int,
    *,
    backend: str | None = None,
    run_id: str | None = None,
    provenance: Mapping[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Build CSV rows from the same stage-result values used by JSON export."""
    from ..result_bundle import canonical_algorithm, canonical_backend
    from ..result_schema import GATE_IDENTITY_FIELDS, RESULT_SCHEMA_VERSION
    from .summaries import _stage_reference

    public_algorithm = canonical_algorithm(algorithm)
    public_backend = canonical_backend(algorithm, backend)
    algorithm_key = public_algorithm.lower()
    rows: list[dict[str, Any]] = []
    for r in stage_results_list:
        # A stage reference, not int(): legacy stages keep their historical
        # numbers in the ``stage`` column and semantic stages (recover)
        # write their id, matching the load_all_stages keying the
        # *stage_configs* mapping uses.
        stage = _stage_reference(r["stage"])
        cfg = stage_configs[stage]

        row: dict[str, Any] = {
            "schema_version": RESULT_SCHEMA_VERSION,
            "run_id": run_id or "",
            **model_id.record(),
            "algorithm": public_algorithm,
            "backend": public_backend,
            "seed": seed,
            "stage": stage,
            "timesteps": int(r["timesteps"]),
        }
        if provenance:
            for key in ("repository_commit", "config_hash", "model_hash"):
                row[key] = provenance.get(key) or ""
        plant_identity = r.get("plant_identity")
        if isinstance(plant_identity, Mapping):
            row.update({f"plant_{key}": value for key, value in plant_identity.items()})

        # ── Hyperparameters (prefixed env_* / <algo>_* keys) ────────
        for key, val in cfg.get("env_kwargs", {}).items():
            row[f"env_{key}"] = val
        if public_backend == "jax-mjx":
            algo_key = "jax_kwargs"
        else:
            algo_key = "sac_kwargs" if algorithm_key == "sac" else "ppo_kwargs"
        for key, val in cfg.get(algo_key, {}).items():
            if key == "policy_kwargs":
                # Flatten net_arch to a string (the <algo>_net_arch column)
                net_arch = val.get("net_arch", [])
                row[f"{algorithm_key}_net_arch"] = str(net_arch)
            elif key == "verbose":
                continue
            else:
                row[f"{algorithm_key}_{key}"] = val
        training = cfg.get("curriculum_kwargs", {})
        for key, val in training.items():
            row[f"curriculum_{key}"] = val

        # ── Metrics ─────────────────────────────────────────────────
        row["best_mean_reward"] = _optional_metric(r.get("best_eval_reward"), digits=2)
        row["best_mean_reward_std"] = _optional_metric(r.get("best_eval_std"), digits=2)
        row["best_eval_step"] = _optional_metric(
            r.get("best_eval_timestep", r.get("best_eval_step")),
        )
        row["best_mean_episode_length"] = _optional_metric(r.get("best_eval_length"), digits=1)
        row["last_mean_reward"] = _optional_metric(r.get("mean_reward"), digits=2)
        row["last_mean_reward_std"] = _optional_metric(r.get("std_reward"), digits=2)
        row["last_mean_episode_length"] = _optional_metric(r.get("mean_episode_length"), digits=1)
        row["last_mean_episode_length_std"] = _optional_metric(r.get("std_episode_length"), digits=1)
        row["mean_forward_vel"] = _optional_metric(r.get("mean_forward_vel"), digits=3)
        row["std_forward_vel"] = _optional_metric(r.get("std_forward_vel"), digits=3)
        row["mean_distance_traveled"] = _optional_metric(r.get("mean_distance_traveled"), digits=3)
        row["mean_success_rate"] = _optional_metric(r.get("mean_success_rate"), digits=4)
        row["training_duration_seconds"] = round(r.get("duration_seconds", 0.0), 1)
        row["selected_model_mean_reward"] = _optional_metric(r.get("best_model_reward"), digits=2)
        row["selected_model_reward_std"] = _optional_metric(r.get("best_model_std_reward"), digits=2)
        row["selected_model_mean_episode_length"] = _optional_metric(r.get("best_model_length"), digits=1)
        row["selected_model_episode_length_std"] = _optional_metric(r.get("best_model_std_length"), digits=1)
        row["selected_model_mean_forward_vel"] = _optional_metric(r.get("best_model_fwd_vel"), digits=3)
        row["selected_model_mean_forward_vel_std"] = _optional_metric(
            r.get("best_model_std_fwd_vel"),
            digits=3,
        )
        row["selected_model_mean_distance"] = _optional_metric(r.get("best_model_distance"), digits=3)
        row["selected_model_success_rate"] = _optional_metric(r.get("best_model_success_rate"), digits=4)

        # A re-judgement can change both the gate and its thresholds. The
        # bundle resolves this block from the verdict before either export.
        # Older results carry only the training curriculum.
        cur = r.get("judged_curriculum", training)
        row.update({key: r[key] for key in GATE_IDENTITY_FIELDS if key in r})
        row.setdefault("gate_kind", cur.get("gate_kind", ""))
        row["reward_threshold"] = cur.get("min_avg_reward", "")
        row["ep_length_threshold"] = cur.get("min_avg_episode_length", "")
        row["forward_vel_threshold"] = cur.get("min_avg_forward_vel", "")
        # hold_quality/v1. Without these a hold-gated stage exports only
        # its reward RAIL, reading as though reward were the gate.
        row["full_horizon_fraction_threshold"] = cur.get("min_full_horizon_fraction", "")
        row["unsupported_duty_ceiling"] = cur.get("max_unsupported_duty", "")
        row["unsupported_duty_ucb_ceiling"] = cur.get("max_unsupported_duty_ucb", "")
        if row["gate_kind"] == STANCE_GATE_V2_KIND:
            # Include the certifying bar and panel size on v2 rows.
            row["clean_stance_lcb_threshold"] = cur.get("min_clean_hold_lcb", "")
            row["stance_eval_episodes"] = cur.get("min_eval_episodes", "")
            row["stance_clean_count"] = _optional_metric(r.get("stance_clean_count"))
            row["stance_clean_lcb"] = _optional_metric(r.get("stance_clean_lcb"), digits=4)
        elif row["gate_kind"] == STANCE_HEADING_GATE_KIND:
            # The six-heading certificate (D-D32): the same bar and panel
            # size, which here state both each heading's panel and the
            # grouped one, and what the certificate measured -- the seeds
            # clean at every heading and their grouped bound.  Only on such
            # a row.
            row["clean_stance_lcb_threshold"] = cur.get("min_clean_hold_lcb", "")
            row["stance_eval_episodes"] = cur.get("min_eval_episodes", "")
            row["stance_heading_clean_seeds"] = _optional_metric(r.get("stance_heading_clean_seeds"))
            row["stance_heading_clean_seed_lcb"] = _optional_metric(r.get("stance_heading_clean_seed_lcb"), digits=4)
        elif row["gate_kind"] == COMMAND_TRACKING_GATE_KIND:
            # command_tracking/v1 (D-D61): the profile, its certifying bars and
            # each family's counts and bounds, so the row does not read as
            # gated on a reward it never declares.  Only on such a row.
            row.update(command_tracking_columns(cur, r))
        row["stage_passed"] = r.get("publication_gate_passed", "")
        row["publication_gate_passed"] = r.get("publication_gate_passed", "")

        # Quality evaluation metrics (eval_* keys from quality eval)
        for key, val in r.items():
            if key.startswith("eval_"):
                row[key] = val

        rows.append(row)
    return rows


def save_results_csv(
    stage_results_list: list[dict[str, Any]],
    stage_configs: "dict[int | str, dict[str, Any]]",
    model_id: ModelId,
    algorithm: str,
    seed: int,
    run_dir: "str | Path",
    *,
    backend: str | None = None,
    run_id: str | None = None,
    provenance: Mapping[str, Any] | None = None,
) -> Path:
    """Save canonical stage rows to ``collected_results.csv``.

    Hyperparameters are retained for cross-run comparison, while every metric shared
    with ``summary.json`` is derived from the same in-memory stage results.
    """
    layout = RunLayout(Path(run_dir), provenance)
    rows = build_results_csv_rows(
        stage_results_list,
        stage_configs,
        model_id,
        algorithm,
        seed,
        backend=backend,
        run_id=run_id,
        provenance=provenance,
    )

    plant_columns = sorted({key for row in rows for key in row if key.startswith("plant_")})
    return write_results_csv(
        rows,
        layout.results_csv,
        fixed_columns=[
            "schema_version",
            "run_id",
            "species",
            "embodiment",
            "algorithm",
            "backend",
            "seed",
            "stage",
            "timesteps",
            "repository_commit",
            "config_hash",
            "model_hash",
            *plant_columns,
        ],
    )


def save_evaluation_episodes(
    stage_dir: str | Path,
    *,
    rewards: Sequence[Any],
    lengths: Sequence[Any],
    forward_velocities: Sequence[Any],
    distances: Sequence[Any],
    successes: Sequence[Any],
    evaluation_seed: int,
    checkpoint_label: str,
    checkpoint_path: str | Path | None = None,
    normalization_path: str | Path | None = None,
) -> Path:
    """Persist per-episode evaluation evidence instead of only aggregates.

    *checkpoint_path* is the checkpoint the episodes were rolled out from;
    its digest is recorded in every row as ``checkpoint_sha256`` so the
    audit can bind the evidence to the checkpoint the bundle certifies.
    *normalization_path* is the VecNormalize statistics file the rollout ran
    under, recorded the same way as ``normalization_sha256``: an SB3
    checkpoint is the pair, and a sidecar rewritten between evaluation and
    bundle save would otherwise be hashed into provenance unbound.  Without
    a sidecar (the retired JAX path had none) it is left out, so the
    evidence carries no such column.

    *successes* are the per-episode flags of the model's success event, one
    per episode, or EMPTY for a model that declares no success keys
    (``evaluation.eval_policy`` records none for it): the evidence then has
    no ``task_success`` column, rather than one that reads False in every
    row by construction.
    """
    if not isinstance(evaluation_seed, int) or isinstance(evaluation_seed, bool) or evaluation_seed < 0:
        raise ValueError("evaluation_seed must be a non-negative integer")
    evidence_hashes: dict[str, str] = {}
    for column, artifact_path, description in (
        ("checkpoint_sha256", checkpoint_path, "evaluated checkpoint"),
        ("normalization_sha256", normalization_path, "evaluated VecNormalize statistics"),
    ):
        if artifact_path is None:
            continue
        from ..result_bundle import sha256_file

        artifact = Path(artifact_path)
        if not artifact.is_file():
            raise ValueError(f"{description} does not exist: {artifact}")
        evidence_hashes[column] = sha256_file(artifact)
    if not checkpoint_label or any(
        character not in "abcdefghijklmnopqrstuvwxyz0123456789_-" for character in checkpoint_label
    ):
        raise ValueError("checkpoint_label must use lowercase letters, digits, '_' or '-'")
    records_success = len(successes) > 0
    counts = {
        len(rewards),
        len(lengths),
        len(forward_velocities),
        len(distances),
        *((len(successes),) if records_success else ()),
    }
    if len(counts) != 1:
        raise ValueError("evaluation metric sequences must have equal lengths")
    if counts == {0}:
        raise ValueError("evaluation evidence must contain at least one episode")

    output = stage_file(stage_dir, f"evaluation_{checkpoint_label}.csv")
    output.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for index, (reward, length, forward_velocity, distance, success) in enumerate(
        zip(
            rewards,
            lengths,
            forward_velocities,
            distances,
            successes if records_success else [None] * len(rewards),
            strict=True,
        ),
        start=1,
    ):
        parsed_success = parse_optional_bool(success) if records_success else None
        if records_success and parsed_success is None:
            raise ValueError(f"evaluation success at episode {index} is not boolean")
        numeric_values = {
            "reward": float(reward),
            "forward velocity": float(forward_velocity),
            "distance": float(distance),
        }
        nonfinite = [name for name, value in numeric_values.items() if not math.isfinite(value)]
        if nonfinite:
            raise ValueError(f"evaluation episode {index} contains non-finite values for: {', '.join(nonfinite)}")
        parsed_length = int(length)
        if isinstance(length, bool) or parsed_length <= 0 or float(length) != parsed_length:
            raise ValueError(f"evaluation length at episode {index} must be a positive integer")
        row: dict[str, Any] = {
            "episode": index,
            "evaluation_seed": evaluation_seed,
            "checkpoint": checkpoint_label,
            "reward": numeric_values["reward"],
            "length": parsed_length,
            "mean_forward_velocity": numeric_values["forward velocity"],
            "distance_traveled": numeric_values["distance"],
        }
        if records_success:
            # "task_success", not "success": this is the model's TASK event
            # (its SUCCESS_KEYS, the Allosaurus' course_complete), never the
            # gate verdict. Under the bare name it was repeatedly misread as
            # the verdict — that lives in hold_gate_report.{txt,json} and
            # stage_summary.txt, never here (gate-pass postmortem, follow-up 1).
            row["task_success"] = parsed_success
        rows.append(row)
    fieldnames = [
        "episode",
        "evaluation_seed",
        "checkpoint",
        "reward",
        "length",
        "mean_forward_velocity",
        "distance_traveled",
        *(("task_success",) if records_success else ()),
    ]
    for column, digest in evidence_hashes.items():
        for row in rows:
            row[column] = digest
        fieldnames.append(column)
    from ..file_io import atomic_write_csv

    # Published atomically: evidence a verdict is read from must never be
    # left half-written by a reclaim (CU-3; the bytes are unchanged).
    return atomic_write_csv(output, fieldnames, rows)
