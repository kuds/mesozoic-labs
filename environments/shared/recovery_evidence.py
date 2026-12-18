"""Read a frozen recovery panel and replay its timed judgments for live gates and bundle audits."""

from __future__ import annotations

import csv
import math
from dataclasses import asdict
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, Mapping

from .curriculum.gate_resolver import thresholds_from_resolution
from .model_id import ModelId
from .recovery_evaluation import (
    EpisodeRecord,
    RecoveryBinding,
    ScheduledPush,
    ShoveRecord,
    judge_recovery_episode,
    judgeable_pushes,
)
from .run_layout import RECOVERY_PANEL_CSV, RECOVERY_SHOVES_CSV, StageLayout


def _rows(
    path: Path, record: type[EpisodeRecord] | type[ShoveRecord], binding: RecoveryBinding
) -> list[dict[str, str]]:
    if not path.is_file():
        raise ValueError(f"{path.name} is missing")
    identity = asdict(binding)
    with path.open(newline="", encoding="utf-8") as source:
        reader = csv.DictReader(source, strict=True)
        header = reader.fieldnames or []
        missing = (set(record.__dataclass_fields__) | set(identity)) - set(header)
        if missing or len(set(header)) != len(header):
            raise ValueError(f"{path.name} has duplicate headers or missing required columns: {sorted(missing)}")
        rows = list(reader)
    for index, row in enumerate(rows, 1):
        if None in row or None in row.values():
            raise ValueError(f"{path.name} row {index} has the wrong number of fields")
        for key, expected in identity.items():
            if not expected or row[key] != expected:
                raise ValueError(f"{path.name} row {index} disagrees with the selected pair or frozen judge ({key})")
    return rows


def _reconcile(row: Mapping[str, str], expected: EpisodeRecord | ShoveRecord) -> None:
    """Require the writer's canonical representation of every derived and identifying field."""
    for key, value in asdict(expected).items():
        if row[key] != str(value):
            raise ValueError(
                f"recovery {type(expected).__name__} seed {expected.panel_seed} records {key}={row[key]!r}, "
                f"expected {value!r} from the scheduled pushes and safe mask"
            )


@lru_cache(maxsize=8)
def _task_schedules(
    model: ModelId, task_sha256: str, seeds: range, dwell_steps: int, build_env: Callable[..., Any]
) -> tuple[int, tuple[tuple[ScheduledPush, ...], ...]]:
    """Cache only immutable reset results, never schedules or outcomes supplied by a resolution.

    The live judge and CSV reader both check every push. They can reuse the reset
    stream while the current task (including plant and schedule PRF) is unchanged.
    """
    with build_env(model, "recover") as env:
        if env.perturbation_capture_velocity_multiple <= 0:
            raise ValueError("recovery panel requires a pushed recover task")
        panels = []
        for seed in seeds:
            env.reset(seed=seed)
            panels.append(judgeable_pushes(env, dwell_steps=dwell_steps))
        return env.max_episode_steps, tuple(panels)


def verified_schedules(
    resolution: Mapping[str, Any], seeds: range, *, dwell_steps: int, horizon: int | None = None
) -> dict[int, tuple[ScheduledPush, ...]]:
    """Require every null and any policy rows to cover the complete schedule of the current task."""
    from .config import build_env
    from .task_fingerprint import stage_task_fingerprint

    schedules = resolution.get("push_schedules_by_seed")
    if not isinstance(schedules, Mapping) or not schedules:
        raise ValueError("missing frozen push schedules; re-freeze the recovery gate")
    expected_seeds = {str(seed) for seed in seeds}
    nulls = resolution["null_manifest"]
    if not isinstance(nulls, Mapping) or not nulls:
        raise ValueError("missing frozen null manifest")
    if set(schedules) != expected_seeds or any(
        null["n_episodes"] != len(seeds) or set(null["successes_by_seed"]) != expected_seeds for null in nulls.values()
    ):
        raise ValueError("recovery episodes and schedules do not match the frozen null panel seeds")

    model = ModelId.from_record(resolution)
    task = stage_task_fingerprint(model, "recover")
    task_horizon, expected_panels = _task_schedules(model, task["task_sha256"], seeds, dwell_steps, build_env)
    if horizon is not None and horizon != task_horizon:
        raise ValueError("recovery panel horizon disagrees with the recover task")
    verified = {}
    for seed, expected in zip(seeds, expected_panels, strict=True):
        frozen = tuple(ScheduledPush(**push) for push in schedules[str(seed)])
        # Directions are float32 trigonometric outputs. Allow for rounding across CPUs.
        if (
            not expected
            or len(frozen) != len(expected)
            or any(
                type(a.start_step) is not int
                or type(a.end_step) is not int
                or a.start_step != b.start_step
                or a.end_step != b.end_step
                or not math.isclose(a.direction_x, b.direction_x, abs_tol=2e-7)
                or not math.isclose(a.direction_y, b.direction_y, abs_tol=2e-7)
                or not math.isclose(a.force_n, b.force_n, rel_tol=1e-12)
                for a, b in zip(frozen, expected, strict=True)
            )
        ):
            raise ValueError(f"frozen push schedule differs from the recover task for seed {seed}")
        verified[seed] = frozen
    return verified


def read_policy_recovery_panel(
    stage_dir: Path,
    *,
    resolution: Mapping[str, Any],
    checkpoint_sha256: str,
    normalization_sha256: str,
    horizon: int,
    panel_seed_start: int,
) -> dict[int, bool]:
    """Reconstruct every episode on its prescribed seed. Neither CSV gets to supply a verdict."""
    layout = StageLayout(stage_dir)
    binding = RecoveryBinding.from_resolution(
        resolution, checkpoint_sha256=checkpoint_sha256, normalization_sha256=normalization_sha256
    )
    try:
        episodes = _rows(layout.file(RECOVERY_PANEL_CSV), EpisodeRecord, binding)
        shoves = _rows(layout.file(RECOVERY_SHOVES_CSV), ShoveRecord, binding)
    except csv.Error as exc:
        raise ValueError(f"malformed recovery CSV: {exc}") from exc
    thresholds = thresholds_from_resolution(resolution)
    if resolution["decision_procedure"]["panel_seed_start"] != panel_seed_start:
        raise ValueError("the frozen recovery panel does not start on the certification_panel seed")
    seeds = range(panel_seed_start, panel_seed_start + len(episodes))
    schedules = verified_schedules(resolution, seeds, horizon=horizon, dwell_steps=thresholds.dwell_steps)

    outcomes: dict[int, bool] = {}
    next_shove = 0
    for episode, (seed, row) in enumerate(zip(seeds, episodes, strict=True), 1):
        mask = row["safe_mask"]
        if set(mask) - {"0", "1"}:
            raise ValueError(f"invalid recovery safe_mask for seed {seed}")
        record, deliveries = judge_recovery_episode(
            controller_id="policy",
            episode=episode,
            panel_seed=seed,
            schedule=schedules[seed],
            safe_mask=[step == "1" for step in mask],
            reward=float(row["reward"]),
            terminated=row["terminated"] == "True",
            truncated=row["truncated"] == "True",
            termination_reason=row["termination_reason"],
            horizon=horizon,
            t_recover_steps=thresholds.t_recover_steps,
            dwell_steps=thresholds.dwell_steps,
        )
        if record.terminated != bool(record.termination_reason.strip()) or record.truncated != (
            record.length == horizon
        ):
            raise ValueError(f"inconsistent recovery terminal flags or termination reason for seed {seed}")
        _reconcile(row, record)
        for delivery in deliveries:
            if next_shove >= len(shoves):
                raise ValueError(f"missing recovery shove for seed {seed}, push {delivery.push_index}")
            _reconcile(shoves[next_shove], delivery)
            next_shove += 1
        outcomes[seed] = record.success
    if next_shove != len(shoves):
        raise ValueError(f"{RECOVERY_SHOVES_CSV} has {len(shoves) - next_shove} extra shove(s)")
    return outcomes
