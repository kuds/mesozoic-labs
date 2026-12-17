"""Read the training runs and historical sweeps under one logs directory.

The model index and the Drive table recognize the same run directories. The
table additionally handles old sweep folders and quarantines bundles whose
evidence or recorded identity conflicts with their location. Nothing is
written, including when the scan runs outside Colab.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any
from zipfile import BadZipFile

import numpy as np

from environments.shared.config import read_recorded_stage_config
from environments.shared.file_io import read_json_object
from environments.shared.model_id import ModelId
from environments.shared.reporting import evaluate_recorded_gate, parse_optional_bool
from environments.shared.reporting.run_index import is_run_dir
from environments.shared.result_bundle import audit_result_bundle, load_provenance, renamed_stage_notes
from environments.shared.result_metrics import summary_metric_columns
from environments.shared.run_exclusions import excluded_run_reason
from environments.shared.run_layout import (
    PUBLICATION_DIRNAME,
    REPORTS_DIRNAME,
    STAGES_DIRNAME,
    ReportLayoutError,
    RunLayout,
    stage_file,
)
from environments.shared.run_tree import CERTIFY, RUN_TREES, SCREEN, run_kind_of, run_placement_error
from environments.shared.species_names import model_ids
from environments.shared.stage_manifest import (
    find_stage_dir,
    load_stage_manifest,
    retired_stage_dir_message,
    stage_ref_from_dirname,
)

Row = dict[str, Any]
_SWEEP = re.compile(r"stage(\d+)_(.+?)_(\d{8}_\d{6})")
_RUN = re.compile(r"(?:(.+?)_)?(\d{8}_\d{6})")


@dataclass
class DriveScan:
    """A fresh set of rows, audit records and migration notices for one scan."""

    rows: list[Row] = field(default_factory=list)
    audits: dict[str, Row] = field(default_factory=dict)
    quarantined: list[Row] = field(default_factory=list)
    skipped_dirs: list[str] = field(default_factory=list)
    retired_stage_dirs: list[tuple[Path, str]] = field(default_factory=list)
    renamed_records: list[tuple[Path, str]] = field(default_factory=list)


def discover_runs(model_dir: Path) -> tuple[list[Path], list[Path]]:
    """Find runs and legacy sweep trials separately, without descending into run artifacts."""
    runs: list[Path] = []
    sweeps: list[Path] = []

    def visit(path: Path, depth: int) -> None:
        if depth > 6 or path.name.startswith(".") or not path.is_dir():
            return
        if path.name in (REPORTS_DIRNAME, STAGES_DIRNAME, PUBLICATION_DIRNAME):
            # These names are also valid run IDs under an algorithm tree.
            if depth != 1 or path.parent.name not in RUN_TREES:
                return
        if depth == 0 and path.name == "zero_action_baselines":
            return
        if path.name == "sweeps":
            sweeps.extend(child for child in sorted(path.iterdir()) if _SWEEP.fullmatch(child.name) and child.is_dir())
        elif _SWEEP.fullmatch(path.name):
            sweeps.append(path)
        elif is_run_dir(path):
            runs.append(path)
        else:
            for child in sorted(path.iterdir()):
                visit(child, depth + 1)

    for child in sorted(model_dir.iterdir()):
        visit(child, 0)
    return runs, sweeps


def _stage_notes(scan: DriveScan, layout: RunLayout) -> None:
    """Name retired folders and records without interpreting them as current stages."""
    run = layout.run_dir
    if not layout.stages_dir.is_dir():
        return
    for child in sorted(layout.stages_dir.iterdir()):
        if not child.is_dir():
            continue
        retired = retired_stage_dir_message(child.name)
        if retired:
            scan.retired_stage_dirs.append((run, retired))
        elif stage_ref_from_dirname(child.name) is not None:
            scan.renamed_records.extend((run, note) for note in renamed_stage_notes(child))


def scan_logs(logs_dir: Path) -> DriveScan:
    """Scan only registered models. A bad bundle does not hide the rest of the table."""
    scan = DriveScan()
    if not logs_dir.is_dir():
        return scan
    models = model_ids()
    species = {model.species for model in models}
    scan.skipped_dirs = sorted(path.name for path in logs_dir.iterdir() if path.is_dir() and path.name not in species)
    for model in models:
        model_dir = model.path(logs_dir)
        if not model_dir.is_dir():
            continue
        runs, sweeps = discover_runs(model_dir)
        for run in runs:
            _scan_run(scan, model, run, run.relative_to(model_dir).as_posix())
        for sweep in sweeps:
            scan.rows.extend(_sweep_rows(model, sweep))
    return scan


def _scan_run(scan: DriveScan, model: ModelId, run: Path, relative: str) -> None:
    """Only a validated canonical source may populate a canonical row."""
    record = {**model.record(), "run_path": relative, "absolute_path": str(run), **audit_result_bundle(run)}
    scan.audits[str(run)] = record
    try:
        if record["canonical"] and record["status"] not in {
            "canonical-valid",
            "canonical-partial",
            "partial",
            "failed",
        }:
            _stage_notes(scan, RunLayout(run))
            scan.quarantined.append(record)
            return

        provenance = load_provenance(run) if record["canonical"] else {}
        if mismatch := run_placement_error(run, model, provenance=provenance):
            raise ReportLayoutError(mismatch)
        layout = RunLayout(run, provenance)
        with layout.reading_stages():
            _stage_notes(scan, layout)
            scan.rows.extend(_training_rows(model, layout, relative, record, provenance))
    except (OSError, ValueError) as exc:
        # An unreadable CSV or redirected folder must not interrupt the scan.
        record["status"] = "canonical-conflict" if record["canonical"] else "legacy-conflict"
        if str(exc) not in record["errors"]:
            record["errors"].append(str(exc))
        scan.quarantined.append(record)


def _csv_rows(path: Path, *, require_stage: bool = False) -> list[Row]:
    """Preserve the notebook's numeric CSV inference and normalize missing cells."""
    if not path.is_file() or not path.stat().st_size:
        return []
    import pandas as pd

    frame = pd.read_csv(path, float_precision="round_trip")
    if require_stage and ("stage" not in frame or frame["stage"].isna().any()):
        raise ValueError(f"{path.name} requires a stage for every result")
    return [
        {str(key): None if pd.isna(value) else value for key, value in record.items()}
        for record in frame.to_dict(orient="records")
    ]


def _stage_key(value: Any) -> int | str:
    """Keep the integer references of numbered stages and all semantic IDs."""
    text = str(value).strip()
    return int(text) if text.isdigit() else text


def _training_rows(model: ModelId, layout: RunLayout, relative: str, report: Row, provenance: Row) -> list[Row]:
    run = layout.run_dir
    kind = run_kind_of(run, provenance=provenance)
    if kind == CERTIFY and excluded_run_reason(run) is not None:
        kind = SCREEN
    common = {
        **model.record(),
        "source": "training",
        "run_path": relative,
        "run_dir": relative,
        "run_kind": kind,
        "bundle_status": report["status"],
        "bundle_manifest_status": report.get("manifest_status"),
        "bundle_errors": "; ".join(report["errors"]),
        "bundle_warnings": "; ".join(report["warnings"]),
        "bundle_certified_deliverables": ", ".join(
            key for key, item in (report.get("deliverables") or {}).items() if item.get("certified") is True
        ),
        "bundle_primary_deliverable": report.get("primary_deliverable") or "",
    }
    csv_rows = _csv_rows(layout.results_csv, require_stage=report["canonical"])
    if not report["canonical"]:
        by_stage = {_stage_key(row["stage"]): row for row in csv_rows if row.get("stage") is not None}
        return _legacy_rows(model, run, common, by_stage)

    # Only an audited, publishable summary can override the CSV. A canonical
    # failed/unfinished bundle must never fall through to the legacy reader.
    summary: Row = {}
    if report["status"] in {"canonical-valid", "canonical-partial"}:
        summary = json.loads(layout.summary_json.read_text(encoding="utf-8"))
    versions = provenance.get("dependency_versions") or {}
    common.update(
        algorithm=summary.get("algorithm") or provenance.get("algorithm") or "",
        backend=summary.get("backend") or provenance.get("backend") or "",
        library_version=versions.get("mesozoic_labs") or "",
        backend_version=summary.get("backend_version") or provenance.get("backend_version") or "",
        run_id=summary.get("run_id") or provenance.get("run_id") or "",
        run_date=summary.get("date") or str(provenance.get("captured_at") or "")[:10],
        seed=summary.get("seed", provenance.get("training_seed", "")),
        n_envs=summary.get("parallel_envs", provenance.get("parallel_envs", "")),
    )
    rows = []
    if summary:
        by_stage = {_stage_key(row["stage"]): row for row in csv_rows}
        for ref, stage in summary["stages"].items():
            key = _stage_key(ref)
            rows.append(
                {
                    **by_stage.get(key, {}),
                    **common,
                    "stage": key,
                    "stage_name": stage["name"],
                    "timesteps": stage["timesteps"],
                    **summary_metric_columns(stage),
                    "stage_passed": stage["stage_passed"],
                }
            )
    else:
        for row in csv_rows:
            key = _stage_key(row["stage"])
            config = read_recorded_stage_config(find_stage_dir(run, key)) or {}
            rows.append(
                {
                    **row,
                    **common,
                    "stage": key,
                    "stage_name": config.get("name", ""),
                    "stage_passed": parse_optional_bool(row.get("stage_passed")),
                }
            )
    return rows


def _run_date(timestamp: str) -> str:
    try:
        return datetime.strptime(timestamp, "%Y%m%d_%H%M%S").strftime("%Y-%m-%d %H:%M")
    except ValueError:
        return ""


def _backend(algorithm: str) -> str:
    return "jax-mjx" if algorithm.startswith("JAX") else "stable-baselines3"


def _history(stage_dir: Path, curriculum: Row) -> Row:
    """Replay a legacy gate only when its full chronological inputs were recorded."""
    try:
        with np.load(stage_file(stage_dir, "evaluations.npz"), allow_pickle=False) as data:
            rewards = data["results"]
            steps = data["timesteps"]
            lengths = data.get("ep_lengths")
        if rewards.ndim != 2 or not rewards.size or len(steps) != len(rewards):
            return {}
        means = rewards.mean(axis=1)
        best = int(means.argmax())
        if lengths is not None and lengths.shape != rewards.shape:
            return {}
        evaluations = [
            {
                "mean_reward": float(mean),
                "mean_episode_length": float(lengths[i].mean()) if lengths is not None else None,
                "n_episodes": len(rewards[i]),
                "mean_forward_vel": None,
                "mean_success_rate": None,
            }
            for i, mean in enumerate(means)
        ]
        return {
            "best_mean_reward": float(means[best]),
            "last_mean_reward": float(means[-1]),
            "timesteps": int(steps[-1]),
            "best_mean_episode_length": evaluations[best]["mean_episode_length"],
            "last_mean_episode_length": evaluations[-1]["mean_episode_length"],
            "stage_passed": evaluate_recorded_gate(curriculum, evaluations),
        }
    except (OSError, EOFError, BadZipFile, KeyError, ValueError, TypeError):
        return {}


def _text_metrics(stage_dir: Path) -> Row:
    """Some early runs kept evaluation results and duration only in stage_summary.txt."""
    try:
        text = stage_file(stage_dir, "stage_summary.txt").read_text(encoding="utf-8")
    except (OSError, UnicodeError):
        return {}
    metrics: Row = {}
    velocity = re.search(r"Avg fwd vel:\s+([-\d.]+)\s*\+/-\s*([-\d.]+)", text)
    if velocity:
        metrics["mean_forward_vel"], metrics["std_forward_vel"] = map(float, velocity.groups())
    for key, pattern in (
        ("mean_success_rate", r"Success rate:\s+([\d.]+)%"),
        ("best_mean_reward", r"Best Model Evaluation.*?\n.*?Reward:\s+([-\d.]+)\s*\+/-"),
        ("best_mean_episode_length", r"Ep length:\s+([-\d.]+)\s*\+/-"),
    ):
        match = re.search(pattern, text, re.DOTALL)
        if match:
            metrics[key] = float(match.group(1))
    if "mean_success_rate" in metrics:
        metrics["mean_success_rate"] /= 100
    duration = re.search(r"Duration:\s+(?:(\d+)h\s*)?(?:(\d+)m\s*)?(?:(\d+)s)?", text)
    if duration and any(duration.groups()):
        h, m, s = (int(value or 0) for value in duration.groups())
        metrics["training_duration_seconds"] = h * 3600 + m * 60 + s
    return metrics


_METRICS = (
    "best_mean_reward",
    "best_mean_episode_length",
    "last_mean_reward",
    "last_mean_episode_length",
    "mean_forward_vel",
    "std_forward_vel",
    "mean_distance_traveled",
    "mean_success_rate",
    "timesteps",
    "training_duration_seconds",
)
_THRESHOLDS = ("reward_threshold", "ep_length_threshold", "forward_vel_threshold")


def _config_block(config: Row, key: str) -> Row:
    block = config.get(key, {})
    if not isinstance(block, dict):
        raise ValueError(f"stage_config.json field {key} must contain an object")
    return block


def _legacy_rows(model: ModelId, run: Path, common: Row, by_stage: dict[int | str, Row]) -> list[Row]:
    """Read flat and nested runs that predate manifests, once per stage in manifest order."""
    match = _RUN.fullmatch(run.name)
    timestamp = _run_date(match.group(2)) if match else ""
    stages = []
    for entry in load_stage_manifest(model).stages:
        directory = find_stage_dir(run, entry.reference)
        if directory.is_dir():
            stages.append((entry.reference, directory, read_recorded_stage_config(directory) or {}))
    fallback = match.group(1) if match else run.name
    if not fallback:
        fallback = next((cfg["algorithm"] for _, _, cfg in stages if cfg.get("algorithm")), run.parent.name)
    rows = []
    for ref, directory, config in stages:
        algorithm = str(config.get("algorithm") or fallback).upper()
        params = _config_block(config, "hyperparameters")
        net = _config_block(params, "policy_kwargs").get("net_arch") or params.get("net_arch")
        rewards = _config_block(config, "reward_weights")
        curriculum = _config_block(config, "curriculum")
        meta = _config_block(config, "run")
        csv_row = by_stage.get(ref, {})
        metrics = _history(directory, curriculum)
        if ref in by_stage:
            if csv_row.get("stage_passed") not in ("", None):
                metrics["stage_passed"] = parse_optional_bool(csv_row["stage_passed"])
            for key in _METRICS:
                if csv_row.get(key) not in ("", None):
                    metrics[key] = csv_row[key]
        else:
            for key, value in _text_metrics(directory).items():
                if metrics.get(key) is None:
                    metrics[key] = value
        rows.append(
            {
                **common,
                "algorithm": algorithm,
                "backend": csv_row.get("backend") or _backend(algorithm),
                "library_version": config.get("library_version", ""),
                "run_id": csv_row.get("run_id") or "",
                "run_date": timestamp,
                "stage": ref,
                "stage_name": config.get("name", ""),
                "seed": meta.get("seed", ""),
                "n_envs": meta.get("n_envs", ""),
                **{
                    f"{algorithm.lower()}_{name}": params.get(name) for name in ("learning_rate", "batch_size", "gamma")
                },
                f"{algorithm.lower()}_net_arch": str(net) if net else "",
                **{
                    f"env_{name}": rewards.get(name)
                    for name in ("alive_bonus", "energy_penalty_weight", "forward_vel_weight", "posture_weight")
                },
                **{key: metrics.get(key) for key in _METRICS},
                "reward_threshold": curriculum.get("min_avg_reward"),
                "ep_length_threshold": curriculum.get("min_avg_episode_length"),
                "forward_vel_threshold": curriculum.get("min_avg_forward_vel"),
                "stage_passed": metrics.get("stage_passed"),
            }
        )
    return rows


def _sweep_rows(model: ModelId, sweep: Path) -> list[Row]:
    """A retired Ray Tune sweep is a table of trials and has no run kind or gate audit."""
    match = _SWEEP.fullmatch(sweep.name)
    assert match is not None
    stage, algorithm, timestamp = match.groups()
    algorithm = algorithm.upper()
    path = sweep / "collected_results.csv"
    if not path.is_file():
        path = sweep / "post_sweep_analysis.csv"
    meta = read_json_object(sweep / "best_trial_config.json") or {}
    relative = f"sweeps/{sweep.name}"
    common = {
        **model.record(),
        "algorithm": algorithm,
        "backend": _backend(algorithm),
        "library_version": meta.get("library_version", ""),
        "run_date": _run_date(timestamp),
        "run_dir": relative,
        "run_path": relative,
        "run_id": "",
        "run_kind": "",
        "source": "sweep" if path.name == "collected_results.csv" else "sweep-analysis",
        "bundle_status": "sweep",
        "bundle_manifest_status": None,
        "bundle_errors": "",
        "bundle_warnings": "",
    }
    rows = []
    try:
        trials = _csv_rows(path)
    except (OSError, ValueError):
        return []
    for row in trials:
        metrics: Row = {}
        for key in (*_METRICS, *_THRESHOLDS, "quality_score", "quality_rank"):
            try:
                metrics[key] = float(row[key]) if row.get(key) is not None else None
            except (ValueError, TypeError):
                metrics[key] = None
        rows.append(
            {
                **common,
                **metrics,
                "trial_id": str(row.get("trial_id") or ""),
                "stage": _stage_key(row.get("stage") or stage),
                "stage_name": row.get("stage_name", ""),
                "seed": row.get("seed", ""),
                "n_envs": row.get("n_envs", ""),
                "stage_passed": parse_optional_bool(row.get("stage_passed")),
                **{
                    key: value
                    for key, value in row.items()
                    if key.startswith(("ppo_", "sac_", "env_", "curriculum_")) and value is not None
                },
            }
        )
    return rows
