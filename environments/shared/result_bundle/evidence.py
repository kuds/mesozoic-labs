"""Cross-check the published summary against the per-episode evidence.

The summary's aggregates have to be reproducible from the recorded evaluation
episodes and agree with the CSV; anything else means the numbers were edited
or the artifacts came from different runs."""

from __future__ import annotations

import csv
import json
import logging
import math
import re
from pathlib import Path
from typing import Any, Mapping, Sequence

from ..constants import HANDOFF_SELECTION_SEED_START, PUBLICATION_SEED_START
from ..curriculum.command_tracking_evidence import COMMAND_TRACKING_NUMERIC_SUMMARY_KEYS, COMMAND_TRACKING_PANEL_CSV
from ..curriculum.command_tracking_gate import COMMAND_TRACKING_GATE_KIND
from ..curriculum.gate_schema import former_artifact_name, renamed_artifact_name_message
from ..curriculum.hold_panel import HOLD_COUNTS, HOLD_STATISTICS, HOLD_SUMMARY_KEYS, hold_panel_metrics
from ..curriculum.recovery_gate import RECOVERY_COUNTS, RECOVERY_GATE_KIND, RECOVERY_SUMMARY_KEYS
from ..curriculum.stance_gate import STANCE_GATE_KIND
from ..curriculum.stance_gate_v2 import STANCE_GATE_V2_KIND
from ..curriculum.stance_heading_gate import STANCE_HEADING_GATE_KIND, STANCE_HEADING_PANEL_CSV
from ..episode_outcome import survival_mask, survived_horizon
from ..file_io import sha256_file
from ..model_id import ModelId
from ..record_fields import is_sha256_digest
from ..result_metrics import DECIMAL_PLACES, FINAL_METRICS, SELECTED_METRICS, SUMMARY_TO_CSV, Metric, evaluation_panel
from ..run_layout import (
    FINAL_EVIDENCE_CSV,
    GATE_RESOLUTION_FILENAME,
    HOLD_PANEL_CSV,
    RECOVERY_PANEL_CSV,
    SELECTED_EVIDENCE_CSV,
    STAGE_CONFIG_FILENAME,
    StageLayout,
)
from ..run_tree import CERTIFY
from ..seed_plan import paired_panel_seeds, recovery_seed_collisions, seed_role_collisions, stage_seed_conflicts
from ..stage_manifest import StageManifestError, find_stage_dir, resolve_stage_key, retired_stage_dir_note
from .errors import ResultBundleError
from .inventory import final_evaluation_pair
from .judgement import resolve_judgement

_logger = logging.getLogger(__name__)

#: Digest columns evaluation evidence may carry, each mapped to the noun its
#: "mixes ..." error uses: the checkpoint the episodes were rolled out from,
#: the task being evaluated and (SB3 only) the VecNormalize statistics.
_EVIDENCE_HASH_COLUMNS = {
    "checkpoint_sha256": "checkpoint hashes",
    "normalization_sha256": "normalization hashes",
    "task_sha256": "task hashes",
}
#: SB3's periodic checkpoints and their sidecars:
#: ``{prefix}_{steps}_steps.zip``, ``{prefix}_vecnormalize_{steps}_steps.pkl``,
#: ``{prefix}_replay_buffer_{steps}_steps.pkl`` (``CheckpointCallback``;
#: mirrored by ``curriculum.checkpoints._CHECKPOINT_KINDS``).
_PERIODIC_CHECKPOINT_NAME = re.compile(
    r"(?P<prefix>.+?)_(?:vecnormalize_|replay_buffer_)?(?P<steps>\d+)_steps\.(?:zip|pkl)"
)


def _optional_csv_number(value: str | None) -> float | None:
    if value is None or not value.strip():
        return None
    try:
        numeric = float(value)
    except ValueError as exc:
        raise ResultBundleError(f"invalid numeric CSV value: {value!r}") from exc
    if not math.isfinite(numeric):
        raise ResultBundleError(f"non-finite numeric CSV value: {value!r}")
    return numeric


def _optional_csv_bool(value: str | None) -> bool | None:
    if value is None or not value.strip():
        return None
    normalized = value.strip().lower()
    if normalized in {"true", "1", "yes"}:
        return True
    if normalized in {"false", "0", "no"}:
        return False
    raise ResultBundleError(f"invalid boolean CSV value: {value!r}")


def _require_positive_int_horizon(
    env_kwargs: Mapping[str, Any],
    *,
    stage: "int | str",
    gate_kind: str,
) -> int:
    """Validate that *env_kwargs* records a finite positive integral ``max_episode_steps``."""
    horizon_value = env_kwargs.get("max_episode_steps")
    if horizon_value is None:
        raise ResultBundleError(
            f"stage {stage} declares gate_kind {gate_kind!r} but its config records no "
            "max_episode_steps, so which episodes reached the horizon cannot be determined"
        )
    if (
        isinstance(horizon_value, bool)
        or not isinstance(horizon_value, (int, float))
        or not math.isfinite(float(horizon_value))
        or int(horizon_value) != horizon_value
    ):
        raise ResultBundleError(
            f"stage {stage} declares gate_kind {gate_kind!r} but its config records a non-integer "
            f"max_episode_steps ({horizon_value!r})"
        )
    horizon = int(horizon_value)
    if horizon < 1:
        raise ResultBundleError(f"stage {stage} records max_episode_steps={horizon}, which no episode can reach")
    return horizon


def _stage_mapping_entry(
    mapping: Mapping[str, Any] | None,
    stage_entry: Any,
    stage_key: str,
    *,
    model_id: ModelId,
) -> Any:
    """Look up a stage entry in a provenance mapping regardless of numeric vs semantic key spelling."""
    if not isinstance(mapping, Mapping):
        return None
    if stage_key in mapping:
        return mapping[stage_key]
    for alias in (stage_entry.id, str(stage_entry.reference)):
        if alias in mapping:
            return mapping[alias]
    for key, value in mapping.items():
        try:
            if resolve_stage_key(model_id, str(key)).id == stage_entry.id:
                return value
        except StageManifestError:
            continue
    return None


def compare_summary_to_csv(
    summary: Mapping[str, Any],
    csv_path: str | Path,
    *,
    tolerance: float = 1e-6,
) -> list[str]:
    """Return contradictions between canonical summary and derived CSV."""
    from ..result_schema import GATE_BINDING_FIELDS, GATE_IDENTITY_FIELDS

    path = Path(csv_path)
    with path.open(newline="", encoding="utf-8") as source:
        rows = list(csv.DictReader(source))
    rows_by_stage: dict[str, dict[str, str]] = {}
    problems: list[str] = []
    for row in rows:
        stage = (row.get("stage") or "").strip()
        if stage in rows_by_stage:
            problems.append(f"CSV contains duplicate stage {stage}")
        rows_by_stage[stage] = row

    summary_stages = summary.get("stages")
    if not isinstance(summary_stages, Mapping):
        return ["summary stages must be an object"]
    if set(rows_by_stage) != set(summary_stages):
        problems.append(f"stage sets differ: summary={sorted(summary_stages)} csv={sorted(rows_by_stage)}")

    numeric_fields = {"timesteps": "timesteps", **SUMMARY_TO_CSV}
    for stage, stage_summary_value in summary_stages.items():
        if stage not in rows_by_stage or not isinstance(stage_summary_value, Mapping):
            continue
        row = rows_by_stage[stage]
        for summary_key, csv_key in numeric_fields.items():
            expected = stage_summary_value.get(summary_key)
            actual = _optional_csv_number(row.get(csv_key))
            if expected is None and actual is None:
                continue
            if expected is None or actual is None or abs(float(expected) - actual) > tolerance:
                problems.append(f"stage {stage} {summary_key}/{csv_key} differs: summary={expected!r} csv={actual!r}")
        # Earlier CSVs could carry Hold statistics omitted by summary.json.
        # New measured panels must agree in both directions, including fields
        # that go missing from just one copy.
        measured_hold = any(key in stage_summary_value or row.get(key) for key in HOLD_COUNTS[1:])
        for summary_key in (*COMMAND_TRACKING_NUMERIC_SUMMARY_KEYS, *HOLD_SUMMARY_KEYS, *RECOVERY_SUMMARY_KEYS):
            if (
                summary_key not in stage_summary_value
                and not (measured_hold and summary_key in HOLD_SUMMARY_KEYS)
                and summary_key not in RECOVERY_SUMMARY_KEYS
            ):
                continue
            expected = stage_summary_value.get(summary_key)
            actual = _optional_csv_number(row.get(summary_key))
            if expected is None and actual is None:
                continue
            if expected is None or actual is None or abs(float(expected) - actual) > tolerance:
                problems.append(f"stage {stage} {summary_key} differs: summary={expected!r} csv={actual!r}")
        if "command_profile" in stage_summary_value and (stage_summary_value.get("command_profile") or "") != (
            row.get("command_profile") or ""
        ):
            problems.append(
                f"stage {stage} command_profile differs: summary={stage_summary_value.get('command_profile')!r} "
                f"csv={row.get('command_profile')!r}"
            )
        # A legacy CSV described the training gate even on a re-judged stage.
        # New exports label both identities. A mixed run can contain both
        # types of rows, so a CSV header alone does not opt a stage in.
        if any(key in stage_summary_value or row.get(key) for key in GATE_BINDING_FIELDS):
            for key in GATE_IDENTITY_FIELDS:
                expected = stage_summary_value.get(key)
                if key not in stage_summary_value or row.get(key) != ("" if expected is None else str(expected)):
                    problems.append(f"stage {stage} {key} differs: summary={expected!r} csv={row.get(key)!r}")
            if (row.get("curriculum_gate_kind") or "") != (stage_summary_value.get("training_gate_kind") or ""):
                problems.append(f"stage {stage} CSV curriculum_gate_kind differs from training_gate_kind")
        expected_passed = stage_summary_value.get("stage_passed")
        actual_passed = _optional_csv_bool(row.get("stage_passed"))
        if expected_passed != actual_passed:
            problems.append(f"stage {stage} stage_passed differs: summary={expected_passed!r} csv={actual_passed!r}")
        expected_publication_gate = stage_summary_value.get("publication_gate_passed")
        actual_publication_gate = _optional_csv_bool(row.get("publication_gate_passed"))
        if expected_publication_gate != actual_publication_gate:
            problems.append(
                f"stage {stage} publication_gate_passed differs: "
                f"summary={expected_publication_gate!r} csv={actual_publication_gate!r}"
            )

        provenance = summary.get("provenance")
        provenance = provenance if isinstance(provenance, Mapping) else {}
        identities: dict[str, Any] = {
            "schema_version": summary.get("schema_version"),
            "species": summary.get("species"),
            "embodiment": summary.get("embodiment"),
            "algorithm": summary.get("algorithm"),
            "backend": summary.get("backend"),
            "seed": summary.get("seed"),
            "run_id": summary.get("run_id"),
            "repository_commit": provenance.get("repository_commit"),
            "config_hash": provenance.get("config_hash"),
            "model_hash": provenance.get("model_hash"),
        }
        plant_identity = summary.get("plant_identity")
        if isinstance(plant_identity, Mapping):
            identities.update({f"plant_{key}": value for key, value in plant_identity.items()})
        for key, expected in identities.items():
            if expected is None:
                continue
            if key not in row:
                problems.append(f"stage {stage} CSV is missing required column {key}")
                continue
            actual_value: Any = row[key]
            if key in {"schema_version", "seed"} and actual_value != "":
                try:
                    actual_value = int(actual_value)
                except ValueError as exc:
                    raise ResultBundleError(f"invalid integer CSV value for {key}: {actual_value!r}") from exc
            if str(actual_value).lower() != str(expected).lower():
                problems.append(f"stage {stage} {key} differs: summary={expected!r} csv={actual_value!r}")
    return problems


def _evaluation_evidence_aggregates(
    evidence_path: Path,
    *,
    checkpoint_label: str,
    expected_episodes: int,
    evaluation_seeds: Sequence[int],
    stage: "int | str",
    course_eligibility: tuple[bool, ...] | None = None,
) -> dict[str, Any]:
    """Parse one fixed-seed episode file and return publication aggregates.

    Every value is a float except the :data:`_EVIDENCE_HASH_COLUMNS`: the
    digests of the checkpoint, task and VecNormalize statistics the
    episodes ran under, each ``None`` for evidence written
    without that column (before it existed, or by the retired sidecar-less JAX path),
    and the optional course counts and rate. Only an explicit ineligible
    start permits a blank task_success cell in a panel with that column.
    """
    required_columns = {
        "episode",
        "evaluation_seed",
        "checkpoint",
        "reward",
        "length",
        "mean_forward_velocity",
        "distance_traveled",
    }
    if not evidence_path.is_file():
        raise ResultBundleError(f"missing {checkpoint_label} evaluation evidence: {evidence_path}")
    with evidence_path.open(newline="", encoding="utf-8") as source:
        reader = csv.DictReader(source)
        fieldnames = set(reader.fieldnames or [])
        rows = list(reader)
    if "success" in fieldnames:
        raise ResultBundleError(
            f"{evidence_path} uses the retired success column. Record task_success for task events."
        )
    success_column = "task_success" if "task_success" in fieldnames else None
    is_course_panel = "course_eligible" in fieldnames
    if is_course_panel != (course_eligibility is not None):
        raise ResultBundleError(f"stage {stage} must record course_eligible exactly for Allosaurus panels")
    if is_course_panel and success_column is None:
        raise ResultBundleError(f"{evidence_path} records course eligibility without task_success")
    missing_columns = sorted(required_columns - fieldnames)
    if missing_columns:
        raise ResultBundleError(
            f"{checkpoint_label} evaluation evidence for stage {stage} is missing columns: {missing_columns}"
        )
    if len(rows) != expected_episodes:
        raise ResultBundleError(
            f"{checkpoint_label} evaluation evidence for stage {stage} has "
            f"{len(rows)} rows; expected {expected_episodes}"
        )

    rewards: list[float] = []
    lengths: list[float] = []
    forward_velocities: list[float] = []
    distances: list[float] = []
    successes: list[float | None] = []
    recorded_seed: int | None = None
    recorded_hashes: dict[str, str | None] = dict.fromkeys(_EVIDENCE_HASH_COLUMNS)
    for expected_episode, row in enumerate(rows, start=1):
        try:
            episode = int(row.get("episode", ""))
            seed = int(row.get("evaluation_seed", ""))
            length = int(row.get("length", ""))
        except (TypeError, ValueError) as exc:
            raise ResultBundleError(
                f"invalid integer in {checkpoint_label} evaluation evidence for stage {stage}"
            ) from exc
        if episode != expected_episode:
            raise ResultBundleError(
                f"{checkpoint_label} evaluation evidence for stage {stage} must number episodes consecutively"
            )
        if seed not in evaluation_seeds:
            raise ResultBundleError(
                f"{checkpoint_label} evaluation seed {seed} for stage {stage} is not recorded in provenance"
            )
        if recorded_seed is None:
            recorded_seed = seed
        elif seed != recorded_seed:
            raise ResultBundleError(f"{checkpoint_label} evaluation evidence for stage {stage} mixes evaluation seeds")
        if row.get("checkpoint") != checkpoint_label:
            raise ResultBundleError(
                f"{checkpoint_label} evaluation evidence for stage {stage} has the wrong checkpoint label"
            )
        for column, plural in _EVIDENCE_HASH_COLUMNS.items():
            digest = (row.get(column) or "").strip() or None
            if digest is not None and not is_sha256_digest(digest):
                raise ResultBundleError(
                    f"{checkpoint_label} evaluation evidence for stage {stage} records a malformed {column}: {digest!r}"
                )
            if expected_episode == 1:
                recorded_hashes[column] = digest
            elif digest != recorded_hashes[column]:
                raise ResultBundleError(f"{checkpoint_label} evaluation evidence for stage {stage} mixes {plural}")
        if length <= 0:
            raise ResultBundleError(f"{checkpoint_label} evaluation episode length for stage {stage} must be positive")
        reward = _optional_csv_number(row.get("reward"))
        forward_velocity = _optional_csv_number(row.get("mean_forward_velocity"))
        distance = _optional_csv_number(row.get("distance_traveled"))
        success = _optional_csv_bool(row.get(success_column)) if success_column is not None else None
        if reward is None or forward_velocity is None or distance is None:
            raise ResultBundleError(f"{checkpoint_label} evaluation evidence for stage {stage} contains blank values")
        if distance < 0:
            raise ResultBundleError(
                f"{checkpoint_label} evaluation episode {episode} for stage {stage} "
                "must have a non-negative XY path length (distance_traveled)"
            )
        if is_course_panel:
            assert course_eligibility is not None
            eligible = _optional_csv_bool(row.get("course_eligible"))
            if eligible != course_eligibility[expected_episode - 1]:
                raise ResultBundleError(
                    f"{checkpoint_label} evaluation episode {episode} for stage {stage} "
                    "course_eligible disagrees with the reset request"
                )
            if eligible is None or eligible != (success is not None):
                raise ResultBundleError(
                    f"{checkpoint_label} evaluation episode {episode} for stage {stage} "
                    "must record task_success exactly for an eligible course start"
                )
        elif success_column is not None and success is None:
            raise ResultBundleError(f"{checkpoint_label} evaluation evidence for stage {stage} contains blank values")
        rewards.append(reward)
        lengths.append(float(length))
        forward_velocities.append(forward_velocity)
        distances.append(distance)
        if success_column is not None:
            successes.append(float(success) if success is not None else None)

    assert recorded_seed is not None
    panel = evaluation_panel(rewards, lengths, forward_velocities, successes, distances)
    # Only an explicit eligibility column licenses publication of course counts.
    if not is_course_panel:
        panel.pop("course_eligible_starts", None)
        panel.pop("course_completions", None)
    return {
        "evaluation_seed": float(recorded_seed),
        **recorded_hashes,
        **{metric.aggregate: panel.get(metric.source) for metric in FINAL_METRICS if metric.aggregate is not None},
    }


def _integral(value: Any) -> int | None:
    """*value* as an int when it is an integer-valued number, else ``None``."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    if isinstance(value, float) and not value.is_integer():
        return None
    return int(value)


def _check_stage_training_record(
    stage_dir: Path,
    *,
    stage: "int | str",
    stage_summary: Mapping[str, Any],
    config_value: Mapping[str, Any],
    warnings: list[str],
) -> None:
    """Cross-check the claimed timesteps against the frozen budget and the checkpoints.

    A resumed short-budget run is legitimate, so trailing the
    ``curriculum.timesteps`` budget (or the invocation's ``run.timesteps``)
    only warns — but it must be visible.  A periodic checkpoint numbered
    beyond the stage's claimed timesteps but within its curriculum budget
    also only warns: it may be a stale artifact of a longer prior session,
    or the legitimate trace of a rollback-resume (the operator resumed from
    an earlier checkpoint after a collapse and retention kept the highest
    pre-rollback one), and the two are indistinguishable here.  A checkpoint
    numbered beyond the curriculum budget cannot belong to this stage's
    training at all, so it fails.
    """
    trained = stage_summary.get("timesteps")
    if isinstance(trained, bool) or not isinstance(trained, int):
        # The summary schema rejects this on its own; nothing to compare.
        return
    curriculum = config_value.get("curriculum", config_value.get("curriculum_kwargs", {}))
    budgets: dict[str, int] = {}
    for label, section in (("curriculum", curriculum), ("run", config_value.get("run"))):
        if not isinstance(section, Mapping) or section.get("timesteps") is None:
            continue
        budget = _integral(section["timesteps"])
        if budget is None or budget <= 0:
            raise ResultBundleError(
                f"stage {stage} config {label}.timesteps must be a positive integer, not {section['timesteps']!r}"
            )
        budgets[label] = budget
    shortfalls = [f"{label} budget of {budget:,}" for label, budget in budgets.items() if trained < budget]
    if shortfalls:
        warnings.append(f"stage {stage} trained {trained:,} timesteps, short of its {' and '.join(shortfalls)}")
    curriculum_budget = budgets.get("curriculum")
    for path in sorted(stage_dir.rglob("*_steps.*")):
        match = _PERIODIC_CHECKPOINT_NAME.fullmatch(path.name)
        if match is None or not path.is_file():
            continue
        steps = int(match["steps"])
        if steps <= trained:
            continue
        name = path.relative_to(stage_dir).as_posix()
        if curriculum_budget is not None and steps > curriculum_budget:
            raise ResultBundleError(
                f"stage {stage} periodic checkpoint {name} records {steps:,} steps, beyond the {trained:,} "
                f"timesteps the summary claims for the stage and beyond its curriculum budget of "
                f"{curriculum_budget:,}, so it cannot belong to this stage's training"
            )
        bound = (
            f"within its curriculum budget of {curriculum_budget:,}"
            if curriculum_budget is not None
            else "with no curriculum budget recorded to bound it"
        )
        warnings.append(
            f"stage {stage} periodic checkpoint {name} records {steps:,} steps, beyond the {trained:,} timesteps "
            f"the summary claims for the stage but {bound}: this may be a rollback-resume (retention keeps the "
            "highest pre-rollback checkpoint) or a stale prior session"
        )


def _compare_evaluation_aggregates(
    stage_summary: Mapping[str, Any],
    aggregates: Mapping[str, Any],
    *,
    stage: "int | str",
    label: str,
    metric_map: Mapping[str, tuple[str, float]],
) -> None:
    for summary_metric, (aggregate_metric, tolerance) in metric_map.items():
        expected = stage_summary.get(summary_metric)
        actual = aggregates[aggregate_metric]
        if actual is None:
            if expected is not None:
                if aggregate_metric != "success_rate" or aggregates.get("course_eligible_starts") == 0:
                    raise ResultBundleError(
                        f"{label} evaluation evidence for stage {stage} cannot substantiate "
                        f"{summary_metric} from course eligibility"
                    )
                raise ResultBundleError(
                    f"summary records {label} evaluation aggregate {summary_metric}={expected!r} for stage "
                    f"{stage}, but its {label} evaluation evidence has no task_success column to derive it from"
                )
            continue
        if expected is None:
            raise ResultBundleError(
                f"summary is missing {label} evaluation aggregate {summary_metric} for stage {stage}"
            )
        if not isinstance(expected, (int, float)) or isinstance(expected, bool):
            raise ResultBundleError(f"summary {summary_metric} for stage {stage} must be numeric")
        if not math.isfinite(float(expected)) or abs(float(expected) - actual) > tolerance:
            raise ResultBundleError(
                f"{label} evaluation aggregate for stage {stage} {summary_metric} differs: "
                f"summary={expected!r} evidence={actual!r}"
            )


def _former_panel_note(panel_path: Path) -> str:
    """A missing panel's note when the panel is there under the name decision D-D82 renamed, else ``""``.

    ``" (<old> is there: <one-hop text>)"`` (``gate_schema.former_artifact_name``,
    ``renamed_artifact_name_message``), set before the closing period of an
    "is missing" refusal's first sentence: the old file is never read as the
    new one, and a bare "is missing" beside it would be untrue.
    """
    old = former_artifact_name(panel_path.name)
    if old is None or not (panel_path.parent / old).is_file():
        return ""
    return f" ({old} is there: {renamed_artifact_name_message(old)})"


def _validate_stance_panel_evidence(
    panel_path: Path,
    curriculum: Mapping[str, Any],
    *,
    env_kwargs: Mapping[str, Any],
    stage: "int | str",
    panel_seed_start: int,
    certified_hash: str | None,
    certified_normalization: str | None,
    task_sha256: str | None,
) -> None:
    """Re-derive the hold verdict from the panel's per-episode measurements.

    Deliberately recomputes rather than reading the verdict recorded in
    ``hold_gate_report.json``.  The whole point of an evidence file is that
    the published claim is reproducible from the episodes behind it; trusting
    a stored ``passed`` would certify the summary rather than the measurement,
    and a summary is exactly what cannot be re-checked.

    The panel is also bound to the provenance's ``certification_panel`` seed
    role (decision D-B17): row ``i`` must have run on ``panel_seed_start +
    i``, the way ``stance_report`` seeds it, so the published rows are the
    registered panel and not a lucky re-draw. Every row must also identify
    the selected checkpoint, normalization statistics and recorded task.

    Reduction and scoring both go through
    :mod:`~environments.shared.curriculum.stance_gate`, so this cannot drift
    from the gate the trainer applied — a second implementation of the
    full-horizon rule or the bound here would recreate the divergence that
    let run ``20260802_203215`` record a pass beside a ``GATE: FAIL`` report.
    """
    from ..curriculum.stance_gate import (
        StanceGateThresholds,
        evaluate_stance_gate,
        stance_panel_from_episode_duties,
    )

    if not panel_path.is_file():
        renamed = _former_panel_note(panel_path)
        raise ResultBundleError(
            f"stage {stage} declares gate_kind {STANCE_GATE_KIND!r} but {panel_path.name} is "
            f"missing, so its duty criteria are unproven{renamed}. Certifying on min_avg_reward alone "
            "would pass a zero-action statue, which is what this gate kind exists to reject."
        )

    lengths: list[float] = []
    duties: list[float | None] = []
    rewards: list[float] = []
    reached_flags: list[bool] = []
    terminated_flags: list[bool] = []
    with panel_path.open(newline="", encoding="utf-8") as source:
        reader = csv.DictReader(source)
        # A hold_quality/v2 panel carries every column read below (its
        # length, reward and touch duties among its own), so without this a
        # v2 file would be scored as a v1 panel; its measurement stamp is the
        # column no v1 panel has.
        if "measurement_version" in (reader.fieldnames or ()):
            raise ResultBundleError(
                f"stage {stage} declares gate_kind {STANCE_GATE_KIND!r} but {panel_path.name} is a "
                f"{STANCE_GATE_V2_KIND} floor-truth panel (it records measurement_version), which this gate "
                "does not score"
            )
        for index, row in enumerate(reader, start=1):
            panel_seed = _integral(_optional_csv_number(row.get("panel_seed")))
            expected_seed = panel_seed_start + index - 1
            if panel_seed != expected_seed:
                raise ResultBundleError(
                    f"hold panel row {index - 1} for stage {stage} ran on panel_seed "
                    f"{row.get('panel_seed') or 'nothing'}, not the certification_panel seed {expected_seed}"
                )
            _require_panel_binding(
                f"stage {stage} {STANCE_GATE_KIND} panel evidence episode {index}",
                checkpoint_sha256=row.get("checkpoint_sha256") or None,
                normalization_sha256=row.get("normalization_sha256") or None,
                task_sha256=row.get("task_sha256") or None,
                expected_pair=(certified_hash, certified_normalization),
                expected_task=task_sha256,
            )
            length = _optional_csv_number(row.get("length"))
            reward = _optional_csv_number(row.get("reward"))
            if length is None or reward is None:
                raise ResultBundleError(f"stage {stage} hold panel episode {index} is missing length or reward")
            lengths.append(length)
            rewards.append(reward)
            terminal = _optional_csv_bool(row.get("terminated"))
            if terminal is None:
                raise ResultBundleError(f"stage {stage} hold panel episode {index} is missing terminated")
            terminated_flags.append(terminal)
            reached = _optional_csv_bool(row.get("reached_horizon"))
            if reached is None:
                raise ResultBundleError(f"stage {stage} hold panel episode {index} is missing reached_horizon")
            reached_flags.append(reached)
            # An empty duty cell means "not measurable for this episode", which
            # is not the same as 0.0 -- zero is the statue's score and the best
            # possible one, so coercing would turn missing evidence into a
            # perfect result.
            duties.append(_optional_csv_number(row.get("unsupported_duty")))
    if not lengths:
        raise ResultBundleError(f"stage {stage} hold panel evidence records no episodes")

    # No default. The horizon decides which episodes count as survivals, so
    # guessing it is a fail-open with a very quiet failure mode: assume 1000
    # against a stage whose real horizon is 2000 and every episode that fell
    # at step 1500 is certified as having reached the horizon. Measured on
    # this function before the guard -- 40 such episodes passed the gate.
    # "We do not know the horizon" must refuse, like every other branch here.
    horizon = _require_positive_int_horizon(env_kwargs, stage=stage, gate_kind=STANCE_GATE_KIND)

    outcomes = survival_mask(lengths, horizon, terminated=terminated_flags)
    for index, (length, claimed, survived) in enumerate(zip(lengths, reached_flags, outcomes), start=1):
        if not length.is_integer() or not 0 < length <= horizon:
            raise ResultBundleError(
                f"stage {stage} hold panel episode {index} has invalid length {length} for horizon {horizon}"
            )
        if claimed != survived:
            raise ResultBundleError(
                f"stage {stage} hold panel episode {index} claims reached_horizon={claimed} but "
                f"its length {length:.0f} and termination record imply reached_horizon={survived} at horizon {horizon}"
            )

    panel = stance_panel_from_episode_duties(
        episode_lengths=lengths,
        episode_duties=duties,
        episode_rewards=rewards,
        episode_terminated=terminated_flags,
        horizon=horizon,
    )
    required = ("min_full_horizon_fraction", "max_unsupported_duty", "max_unsupported_duty_ucb")
    missing = [key for key in required if curriculum.get(key) is None]
    if missing:
        raise ResultBundleError(
            f"stage {stage} declares gate_kind {STANCE_GATE_KIND!r} without {', '.join(missing)}, "
            "so its evidence cannot be scored"
        )
    thresholds = StanceGateThresholds.from_curriculum(curriculum)
    passed, failures = evaluate_stance_gate(panel, thresholds)
    if not passed:
        raise ResultBundleError(
            f"stage {stage} publication gate fails {STANCE_GATE_KIND}, re-derived from "
            f"{panel_path.name}: " + "; ".join(failures)
        )


def evaluation_task_sha256(config: Mapping[str, Any], *, stage: int | str) -> str:
    """Require the task recorded by the stage before accepting any of its evaluation panels."""
    fingerprint = config.get("task_fingerprint")
    digest = fingerprint.get("task_sha256") if isinstance(fingerprint, Mapping) else None
    if not is_sha256_digest(digest):
        raise ResultBundleError(f"stage {stage} records no task fingerprint with a valid task_sha256")
    return digest


def _require_panel_binding(
    prefix: str,
    *,
    checkpoint_sha256: str | None,
    normalization_sha256: str | None,
    task_sha256: str | None,
    expected_pair: tuple[str | None, str | None],
    expected_task: str | None,
    label: str = "selected",
) -> None:
    """Bind general evaluations and gate-specific panels to the same policy, statistics and task."""
    model_hash, normalization_hash = expected_pair
    if not is_sha256_digest(expected_task):
        raise ResultBundleError(
            f"{prefix} cannot be verified because the stage records no task fingerprint with a valid task_sha256"
        )
    if not task_sha256:
        raise ResultBundleError(f"{prefix} records no task_sha256")
    if not is_sha256_digest(task_sha256) or task_sha256 != expected_task:
        raise ResultBundleError(f"{prefix} ran under task {task_sha256}, not the task the stage ran {expected_task}")
    if not checkpoint_sha256:
        raise ResultBundleError(f"{prefix} records no checkpoint_sha256")
    if not is_sha256_digest(checkpoint_sha256) or checkpoint_sha256 != model_hash:
        raise ResultBundleError(
            f"{prefix} was produced by checkpoint {checkpoint_sha256}, not the certified {label} checkpoint {model_hash}"
        )
    if not normalization_sha256 and normalization_hash is not None:
        raise ResultBundleError(f"{prefix} records no normalization_sha256")
    if normalization_sha256 != normalization_hash or (
        normalization_sha256 is not None and not is_sha256_digest(normalization_sha256)
    ):
        raise ResultBundleError(
            f"{prefix} ran under VecNormalize statistics {normalization_sha256}, "
            f"not the certified {label} statistics {normalization_hash}"
        )


def _compare_hold_panel(
    stage: int | str,
    summary: Mapping[str, Any] | None,
    curriculum: Mapping[str, Any],
    result: Mapping[str, Any],
) -> None:
    """A passing panel must also reproduce the published counts and grouped bound."""
    if summary is None or not any(key in summary for key in HOLD_SUMMARY_KEYS):
        return  # Earlier summaries carried only the verdict.
    kind = curriculum["gate_kind"]
    _, fraction, bound = HOLD_STATISTICS[kind]
    for key, value in hold_panel_metrics(kind, curriculum, result).items():
        if key in (fraction, bound):
            value = round(value, DECIMAL_PLACES["fraction"])
        if key in summary and (isinstance(summary[key], bool) or summary[key] != value):
            raise ResultBundleError(f"stage {stage} {key} differs: summary={summary[key]!r} Hold panel={value!r}")


def _validate_stance_v2_panel_evidence(
    panel_path: Path,
    curriculum: Mapping[str, Any],
    *,
    env_kwargs: Mapping[str, Any],
    stage: "int | str",
    panel_seed_start: int,
    certified_hash: "str | None",
    certified_normalization: "str | None",
    model_id: ModelId,
    task_sha256: "str | None",
    stage_summary: Mapping[str, Any] | None = None,
) -> None:
    """Re-derive a ``hold_quality/v2`` pass from the panel's per-episode floor-truth rows.

    The v2 twin of :func:`_validate_stance_panel_evidence`, and stricter on
    the binding: the published claim must be reproducible from
    ``hold_panel_selected.csv`` alone, and those rows must be shown to
    describe the published policy.  Refused:

    * an absent file, a v1 panel file (it lacks the v2 columns), or any row
      ``read_stance_v2_panel`` cannot read;
    * a row that did not run on ``panel_seed_start + i`` (D-B17);
    * rows that record no ``checkpoint_sha256``, a stage with no certified
      checkpoint to bind them to, or rows for another checkpoint -- and,
      when the provenance certifies a VecNormalize sidecar, rows that record
      none or another one;
    * rows rolled under another task than the one the stage records
      (*task_sha256*: ``task_fingerprint.json`` / ``stage_config.json``), or
      a stage that records none -- another ``[env]`` block or plant scores
      another number under the same rows;
    * rows measured under another ``MEASUREMENT_VERSION`` than this
      checkout's, or under another measurement DEFINITION -- the constants
      and the *model_id*'s ``FOOT_SUPPORT`` entry, whose digest
      (``gait.constants.measurement_definition_sha256``) every row stamps --
      even with the version unbumped: the same key names would score other
      quantities;
    * no ``max_episode_steps`` (the horizon decides which episodes count);
    * a file recorded without the column of a metric a declared criterion
      reads (``stance_gate_v2.unrecorded_criteria``: a metric added after
      the panel was rolled), named, rather than every episode failed as
      unmeasured -- re-rolling the panel measures it;
    * a recorded ``reached_horizon`` or ``clean`` flag that the
      re-derivation contradicts;
    * and, of course, a re-derived verdict that fails --
      :func:`~environments.shared.curriculum.stance_gate_v2.evaluate_stance_v2_gate`
      with strict thresholds, the statue reference the rows record, and the
      settle window checked against the stage's control step.

    Without this arm a recorded v2 PASS would take the legacy loop below and
    publish on ``min_avg_reward`` alone, the rail the statue clears.
    """
    from ..curriculum.stance_gate_v2 import (
        StanceV2Thresholds,
        evaluate_stance_v2_gate,
        read_stance_v2_panel,
        unrecorded_criteria,
    )
    from ..gait.constants import MEASUREMENT_VERSION, measurement_definition_sha256
    from ..gait.morphology import measurement_definition
    from ..gait.stance_metrics import STANCE_METRIC_FIELDS

    kind = STANCE_GATE_V2_KIND
    if not panel_path.is_file():
        renamed = _former_panel_note(panel_path)
        raise ResultBundleError(
            f"stage {stage} declares gate_kind {kind!r} but {panel_path.name} is missing, so no episode's "
            f"floor-truth classification can be re-derived{renamed}. Certifying on min_avg_reward alone would "
            "pass a zero-action statue, which is what this gate kind exists to reject."
        )
    try:
        evidence = read_stance_v2_panel(panel_path)
    except (OSError, ValueError) as exc:
        raise ResultBundleError(f"stage {stage} {kind} panel evidence cannot be read: {exc}") from exc
    for index, seed in enumerate(evidence.panel_seeds):
        if seed != panel_seed_start + index:
            raise ResultBundleError(
                f"hold panel row {index} for stage {stage} ran on panel_seed {seed}, not the "
                f"certification_panel seed {panel_seed_start + index}"
            )
    _require_panel_binding(
        f"stage {stage} {kind} panel evidence",
        checkpoint_sha256=evidence.checkpoint_sha256,
        normalization_sha256=evidence.normalization_sha256,
        task_sha256=evidence.task_sha256,
        expected_pair=(certified_hash, certified_normalization),
        expected_task=task_sha256,
    )
    if evidence.measurement_version != MEASUREMENT_VERSION:
        raise ResultBundleError(
            f"stage {stage} {kind} panel evidence was measured under {evidence.measurement_version!r}, not "
            f"this checkout's {MEASUREMENT_VERSION!r}; its metrics would be scored under other definitions"
        )
    # The version is a promise to bump; the definition digest is what the
    # promise is about.  A constant or registry edit with no bump would
    # otherwise publish rows measured under definitions this checkout no
    # longer implements, as the judge (which compares them key by key) would
    # not have admitted.
    expected_definition = measurement_definition_sha256(measurement_definition(model_id))
    if evidence.measurement_definition_sha256 != expected_definition:
        raise ResultBundleError(
            f"stage {stage} {kind} panel evidence was measured under definition "
            f"{evidence.measurement_definition_sha256}, not this checkout's {expected_definition} for {model_id} "
            "(its constants and support-registry entry); its metrics would be scored under other definitions"
        )
    horizon = _require_positive_int_horizon(env_kwargs, stage=stage, gate_kind=kind)
    for index, (episode, claimed) in enumerate(zip(evidence.episodes, evidence.reached_horizon)):
        if claimed != survived_horizon(episode.length, horizon, terminated=episode.terminated):
            raise ResultBundleError(
                f"stage {stage} hold panel episode {index} claims reached_horizon={claimed} but its length "
                f"{episode.length}, terminated={episode.terminated} and horizon {horizon} disagree"
            )
    try:
        thresholds = StanceV2Thresholds.from_curriculum(curriculum)
    except ValueError as exc:
        raise ResultBundleError(f"stage {stage} declares {kind} without a scorable gate: {exc}") from exc
    unrecorded = unrecorded_criteria(thresholds, set(STANCE_METRIC_FIELDS) - set(evidence.absent_metrics))
    if unrecorded:
        named = ", ".join(key if key == metric else f"{key} ({metric})" for key, metric in unrecorded)
        raise ResultBundleError(
            f"stage {stage} {kind} panel evidence {panel_path.name} has no column for the declared {named}: the "
            "panel was rolled before the metric existed, so it was never measured on it; re-roll the panel on the "
            "certified pair to measure it"
        )
    try:
        control_dt = float(env_kwargs.get("timestep", 0.002)) * int(env_kwargs.get("frame_skip", 5))
    except (TypeError, ValueError) as exc:
        raise ResultBundleError(f"stage {stage} records an unreadable timestep or frame_skip: {exc}") from exc
    result = evaluate_stance_v2_gate(
        evidence.episodes, thresholds, horizon=horizon, statue=evidence.statue, control_dt=control_dt
    )
    rederived = [not reasons for reasons in result.episode_reasons]
    if rederived != evidence.recorded_clean:
        index = next(i for i, (a, b) in enumerate(zip(rederived, evidence.recorded_clean)) if a != b)
        raise ResultBundleError(
            f"stage {stage} hold panel episode {index} records clean={evidence.recorded_clean[index]} but "
            f"re-derives clean={rederived[index]} under the declared gate"
        )
    if not result.passed:
        raise ResultBundleError(
            f"stage {stage} publication gate fails {kind}, re-derived from {panel_path.name}: "
            + "; ".join(result.failures)
        )
    _compare_hold_panel(stage, stage_summary, curriculum, result.as_dict())


def _same_statue_reference(a: Any, b: Any) -> bool:
    """Whether two statue references are the same reading (NaN equal to NaN; ``None`` only to ``None``)."""
    if a is None or b is None:
        return a is None and b is None

    def same(x: float, y: float) -> bool:
        return (math.isnan(x) and math.isnan(y)) or x == y

    return (
        a.n_episodes == b.n_episodes
        and a.n_full_horizon == b.n_full_horizon
        and same(a.mean_reward, b.mean_reward)
        and len(a.foot_load_share) == len(b.foot_load_share)
        and all(same(x, y) for x, y in zip(a.foot_load_share, b.foot_load_share))
    )


def _validate_stance_heading_panel_evidence(
    panel_path: Path,
    curriculum: Mapping[str, Any],
    *,
    env_kwargs: Mapping[str, Any],
    stage: "int | str",
    panel_seed_start: int,
    certified_hash: "str | None",
    certified_normalization: "str | None",
    model_id: ModelId,
    task_sha256: "str | None",
    stage_summary: Mapping[str, Any] | None = None,
) -> None:
    """Re-derive a six-heading certificate's pass (``hold_quality_heading/v1``, D-D32) from its grid CSV alone.

    The certificate twin of :func:`_validate_stance_v2_panel_evidence`: the
    published claim must be reproducible from ``hold_heading_panel_selected.csv``
    -- never the report's recorded ``passed`` -- and those rows must describe
    the published policy on the registered seeds at every heading.  Refused:

    * an absent file, a v2 panel file (it lacks ``role`` / ``yaw_deg``), or
      any row ``read_stance_heading_panel`` cannot read;
    * a protocol other than ``whole_scene_yaw/v1`` or a grid other than its
      six headings in order;
    * a seed block that does not start at the certification panel seed
      ``panel_seed_start`` (D-B17), and a policy grid -- or, where a
      statue-relative criterion is declared, a statue grid -- that is not
      the complete, unique Cartesian product of those seeds and headings
      (a missing heading or a duplicated pair among them);
    * a policy not rolled deterministically;
    * rows for another checkpoint or VecNormalize sidecar than the certified
      pair, another task than the stage records, another
      ``MEASUREMENT_VERSION`` or measurement definition, or another gate
      (``gate_sha256`` against the digest of the block the stage records);
    * a horizon or control step that is not the stage's, or a recorded
      ``reached_horizon`` that a row's length contradicts;
    * a declared criterion whose metric the file was recorded without;
    * a heading whose stamped statue reference is not the one its statue
      rows reduce to;
    * a recorded ``clean`` flag the re-derivation contradicts;
    * and a re-derived certificate that fails.
    """
    from ..curriculum.gate_schema import gate_config_sha256, gate_config_view
    from ..curriculum.stance_gate_v2 import StanceV2Thresholds, unrecorded_criteria
    from ..curriculum.stance_heading_gate import (
        HEADING_PROTOCOL,
        evaluate_stance_heading_gate,
        grid_refusals,
        read_stance_heading_panel,
        statue_references,
        validate_heading_grid,
    )
    from ..gait.constants import MEASUREMENT_VERSION, measurement_definition_sha256
    from ..gait.morphology import measurement_definition
    from ..gait.stance_metrics import STANCE_METRIC_FIELDS

    kind = STANCE_HEADING_GATE_KIND
    if not panel_path.is_file():
        renamed = _former_panel_note(panel_path)
        raise ResultBundleError(
            f"stage {stage} declares gate_kind {kind!r} but {panel_path.name} is missing, so no heading's "
            f"floor-truth classification can be re-derived{renamed}. A yaw-zero panel or min_avg_reward cannot "
            "stand in for the grid."
        )
    try:
        evidence = read_stance_heading_panel(panel_path)
    except (OSError, ValueError) as exc:
        raise ResultBundleError(f"stage {stage} {kind} grid evidence cannot be read: {exc}") from exc
    if evidence.protocol != HEADING_PROTOCOL:
        raise ResultBundleError(
            f"stage {stage} {kind} grid evidence was rolled under protocol {evidence.protocol!r}, not "
            f"{HEADING_PROTOCOL!r}"
        )
    try:
        grid = validate_heading_grid(evidence.heading_grid_deg)
    except ValueError as exc:
        raise ResultBundleError(f"stage {stage} {kind} grid evidence's heading grid is refused: {exc}") from exc
    if evidence.seed_start != panel_seed_start or evidence.n_seeds < 1:
        raise ResultBundleError(
            f"stage {stage} {kind} grid evidence starts its seed block at {evidence.seed_start} "
            f"({evidence.n_seeds} seeds), not the certification_panel seed {panel_seed_start}"
        )
    seeds = [panel_seed_start + index for index in range(evidence.n_seeds)]
    problems = grid_refusals(evidence.policy, seeds=seeds, grid=grid)
    if problems:
        raise ResultBundleError(f"stage {stage} {kind} grid evidence's policy rows: {'; '.join(problems)}")
    if not evidence.policy_deterministic:
        raise ResultBundleError(
            f"stage {stage} {kind} grid evidence records a policy that was not rolled deterministically, so its "
            "rows do not pair by seed across headings"
        )
    _require_panel_binding(
        f"stage {stage} {kind} grid evidence",
        checkpoint_sha256=evidence.checkpoint_sha256,
        normalization_sha256=evidence.normalization_sha256,
        task_sha256=evidence.task_sha256,
        expected_pair=(certified_hash, certified_normalization),
        expected_task=task_sha256,
    )
    if evidence.measurement_version != MEASUREMENT_VERSION:
        raise ResultBundleError(
            f"stage {stage} {kind} grid evidence was measured under {evidence.measurement_version!r}, not this "
            f"checkout's {MEASUREMENT_VERSION!r}"
        )
    expected_definition = measurement_definition_sha256(measurement_definition(model_id))
    if evidence.measurement_definition_sha256 != expected_definition:
        raise ResultBundleError(
            f"stage {stage} {kind} grid evidence was measured under definition "
            f"{evidence.measurement_definition_sha256}, not this checkout's {expected_definition} for {model_id}"
        )
    current_gate = gate_config_sha256(gate_config_view(curriculum))
    if evidence.gate_sha256 != current_gate:
        raise ResultBundleError(
            f"stage {stage} {kind} grid evidence was scored under gate {evidence.gate_sha256}, not the gate the "
            f"stage records ({current_gate})"
        )
    horizon = _require_positive_int_horizon(env_kwargs, stage=stage, gate_kind=kind)
    try:
        control_dt = float(env_kwargs.get("timestep", 0.002)) * int(env_kwargs.get("frame_skip", 5))
    except (TypeError, ValueError) as exc:
        raise ResultBundleError(f"stage {stage} records an unreadable timestep or frame_skip: {exc}") from exc
    if evidence.horizon != horizon or abs(evidence.control_dt - control_dt) > 1e-9:
        raise ResultBundleError(
            f"stage {stage} {kind} grid evidence was rolled at horizon {evidence.horizon} and control step "
            f"{evidence.control_dt:g} s, but the stage ran {horizon} steps at {control_dt:g} s"
        )
    rows = [
        *zip(evidence.policy, evidence.policy_reached_horizon),
        *zip(evidence.statue, evidence.statue_reached_horizon),
    ]
    for row, claimed in rows:
        if claimed != survived_horizon(row.metrics.length, horizon, terminated=row.metrics.terminated):
            raise ResultBundleError(
                f"stage {stage} {kind} grid row (seed {row.seed}, {row.yaw_deg:+g} deg) claims reached_horizon="
                f"{claimed} but its length {row.metrics.length}, terminated={row.metrics.terminated} "
                f"and horizon {horizon} disagree"
            )
    try:
        thresholds = StanceV2Thresholds.from_curriculum(curriculum)
    except ValueError as exc:
        raise ResultBundleError(f"stage {stage} declares {kind} without a scorable gate: {exc}") from exc
    unrecorded = unrecorded_criteria(thresholds, set(STANCE_METRIC_FIELDS) - set(evidence.absent_metrics))
    if unrecorded:
        named = ", ".join(key if key == metric else f"{key} ({metric})" for key, metric in unrecorded)
        raise ResultBundleError(
            f"stage {stage} {kind} grid evidence {panel_path.name} has no column for the declared {named}: the "
            "grid was rolled before the metric existed; re-roll the certificate on the certified pair"
        )
    statue_by_heading: dict[float, Any] = {}
    if thresholds.declares_statue_criteria():
        problems = grid_refusals(evidence.statue, seeds=seeds, grid=grid)
        if problems:
            raise ResultBundleError(f"stage {stage} {kind} grid evidence's statue rows: {'; '.join(problems)}")
        statue_by_heading = statue_references(evidence.statue, horizon=horizon, grid=grid)
        for yaw, reference in statue_by_heading.items():
            stamped = evidence.statue_by_heading.get(yaw)
            if not _same_statue_reference(reference, stamped):
                raise ResultBundleError(
                    f"stage {stage} {kind} grid evidence stamps the {yaw:+g} deg statue reference "
                    f"{None if stamped is None else stamped.as_dict()}, not the one its statue rows reduce to "
                    f"({reference.as_dict()})"
                )
    result = evaluate_stance_heading_gate(
        evidence.policy,
        thresholds,
        horizon=horizon,
        seeds=seeds,
        statue_by_heading=statue_by_heading,
        control_dt=control_dt,
        grid=grid,
    )
    rederived = {
        (seed, yaw): not reasons
        for yaw, heading in result.per_heading
        for seed, reasons in zip(seeds, heading.episode_reasons)
    }
    for row, recorded in zip(evidence.policy, evidence.policy_clean):
        if rederived.get((row.seed, row.yaw_deg)) != recorded:
            raise ResultBundleError(
                f"stage {stage} {kind} grid row (seed {row.seed}, {row.yaw_deg:+g} deg) records clean={recorded} "
                f"but re-derives clean={rederived.get((row.seed, row.yaw_deg))} under the declared gate"
            )
    if not result.passed:
        raise ResultBundleError(
            f"stage {stage} publication gate fails {kind}, re-derived from {panel_path.name}: "
            + "; ".join(result.failures)
        )
    _compare_hold_panel(stage, stage_summary, curriculum, result.as_dict())


def _validate_command_tracking_panel_evidence(
    panel_path: Path,
    curriculum: Mapping[str, Any],
    *,
    env_kwargs: Mapping[str, Any],
    stage: "int | str",
    panel_seed_start: int,
    certified_hash: "str | None",
    certified_normalization: "str | None",
    task_sha256: "str | None",
    parent_checkpoint_sha256: "str | None",
    warnings: list[str],
    provenance: Mapping[str, Any] | None = None,
) -> None:
    """Re-derive a ``command_tracking/v1`` pass from ``command_tracking_panel_selected.csv`` alone (D-D61).

    The command twin of :func:`_validate_stance_v2_panel_evidence`: the
    published claim must be reproducible from the panel CSV -- never the
    report's recorded ``passed`` -- and its rows must describe the published
    policy on the stage's own panel.  Refused:

    * an absent file, or any row ``read_command_tracking_panel`` cannot read;
    * another profile than the stage declares, a panel that does not start
      at the ``certification_panel`` seed (D-B17), or a policy not rolled
      deterministically;
    * rows for another checkpoint or VecNormalize sidecar than the certified
      pair, another task than the stage records, or another gate
      (``gate_sha256`` against the digest of the block the stage records);
    * a stage that records no live command config, and rows rolled at
      another horizon or control step than the stage ran;
    * seeds or families that are not the panel the stage's thresholds and
      command plan from the certification seed, and reference rows that are
      not the parent checkpoint the stage entered on, on the same seeds;
    * a recorded ``success`` flag the re-derivation contradicts;
    * and a re-derived verdict that fails --
      :func:`~environments.shared.curriculum.command_tracking_gate.evaluate_command_tracking_gate`
      under the stage's own command config, which also refuses records
      reduced under another measurement (tolerances, ``yaw_rate_max``, the
      protocol or the gait metrics' definition).

    A panel counted under ``locomotion_metrics.EARLIER_GAIT_MEASUREMENT`` is
    checked under that count.  When it passes, the pass stands and
    *warnings* names the count.

    Without this arm a recorded pass would take the legacy loop below and
    publish on whichever reward threshold the block happened to set.
    """
    from ..command_tracking_panel import plan_command_panel
    from ..curriculum.command_tracking_evidence import read_command_tracking_panel
    from ..curriculum.command_tracking_gate import (
        command_config_from,
        evaluate_command_tracking_gate,
        thresholds_from_curriculum,
    )
    from ..curriculum.gate_schema import gate_config_sha256, gate_config_view
    from ..gait.locomotion_metrics import EARLIER_GAIT_MEASUREMENT, GAIT_MEASUREMENT

    kind = COMMAND_TRACKING_GATE_KIND
    if not panel_path.is_file():
        raise ResultBundleError(
            f"stage {stage} declares gate_kind {kind!r} but {panel_path.name} is missing, so no command episode can "
            "be re-derived; the reward return cannot stand in for the panel"
        )
    try:
        evidence = read_command_tracking_panel(panel_path)
    except (OSError, ValueError) as exc:
        raise ResultBundleError(f"stage {stage} {kind} panel evidence cannot be read: {exc}") from exc
    try:
        thresholds = thresholds_from_curriculum(curriculum)
    except ValueError as exc:
        raise ResultBundleError(f"stage {stage} declares {kind} without a scorable gate: {exc}") from exc
    if evidence.profile != thresholds.profile:
        raise ResultBundleError(
            f"stage {stage} {kind} panel evidence was scored under profile {evidence.profile!r}, not the stage's "
            f"{thresholds.profile!r}"
        )
    if evidence.seed_start != panel_seed_start:
        raise ResultBundleError(
            f"stage {stage} {kind} panel evidence starts its panel at seed {evidence.seed_start}, not the "
            f"certification_panel seed {panel_seed_start}"
        )
    if not evidence.policy_deterministic:
        raise ResultBundleError(f"stage {stage} {kind} panel evidence records a policy not rolled deterministically")
    _require_panel_binding(
        f"stage {stage} {kind} panel evidence",
        checkpoint_sha256=evidence.checkpoint_sha256,
        normalization_sha256=evidence.normalization_sha256,
        task_sha256=evidence.task_sha256,
        expected_pair=(certified_hash, certified_normalization),
        expected_task=task_sha256,
    )
    current_gate = gate_config_sha256(gate_config_view(curriculum))
    if evidence.gate_sha256 != current_gate:
        raise ResultBundleError(
            f"stage {stage} {kind} panel evidence was scored under gate {evidence.gate_sha256}, not the gate the "
            f"stage records ({current_gate})"
        )
    try:
        command_config = command_config_from(env_kwargs.get("command_config"))
    except (TypeError, ValueError) as exc:
        raise ResultBundleError(f"stage {stage} records an unreadable command_config: {exc}") from exc
    if command_config is None:
        raise ResultBundleError(
            f"stage {stage} declares gate_kind {kind!r} but its config records no live command_config, so there is "
            "no command its panel could have tracked"
        )
    horizon = _require_positive_int_horizon(env_kwargs, stage=stage, gate_kind=kind)
    try:
        control_dt = float(env_kwargs.get("timestep", 0.002)) * int(env_kwargs.get("frame_skip", 5))
    except (TypeError, ValueError) as exc:
        raise ResultBundleError(f"stage {stage} records an unreadable timestep or frame_skip: {exc}") from exc
    rows = [*evidence.policy, *evidence.reference]
    if (
        evidence.horizon != horizon
        or abs(evidence.control_dt - control_dt) > 1e-9
        or any(row.horizon != horizon or abs(row.dt - control_dt) > 1e-9 for row in rows)
    ):
        raise ResultBundleError(
            f"stage {stage} {kind} panel evidence was rolled at horizon {evidence.horizon} and control step "
            f"{evidence.control_dt:g} s, but the stage ran {horizon} steps at {control_dt:g} s"
        )
    plan = plan_command_panel(thresholds, command_config, seed_start=panel_seed_start)
    if provenance is not None and provenance.get("run_kind", CERTIFY) == CERTIFY:
        # Rare command families may need seeds beyond the registered hold/recover block.
        selection = plan_command_panel(thresholds, command_config, seed_start=HANDOFF_SELECTION_SEED_START)
        collisions = seed_role_collisions(
            provenance["seed_roles"],
            parallel_envs=provenance["parallel_envs"],
            certification_seeds=plan.seeds,
            selection_seeds=selection.seeds,
        )
        if collisions:
            raise ResultBundleError(f"stage {stage} command panel is not held out: " + "; ".join(collisions))
    if [row.seed for row in evidence.policy] != list(plan.seeds) or [row.family for row in evidence.policy] != list(
        plan.families
    ):
        raise ResultBundleError(
            f"stage {stage} {kind} panel evidence's policy rows are not the panel the stage's thresholds and command "
            f"plan from seed {panel_seed_start} (seeds {list(plan.seeds)[:6]}...)"
        )
    reference = None
    if evidence.reference:
        if evidence.reference_checkpoint_sha256 is None or evidence.reference_checkpoint_sha256 != (
            parent_checkpoint_sha256
        ):
            raise ResultBundleError(
                f"stage {stage} {kind} panel evidence's reference rows were rolled on checkpoint "
                f"{evidence.reference_checkpoint_sha256!r}, not the parent checkpoint the stage entered on "
                f"({parent_checkpoint_sha256!r})"
            )
        if [row.seed for row in evidence.reference] != list(plan.seeds) or [
            row.family for row in evidence.reference
        ] != list(plan.families):
            raise ResultBundleError(
                f"stage {stage} {kind} panel evidence's reference rows are not the planned panel "
                "(other seeds or families)"
            )
        reference = list(evidence.reference)
    earlier = evidence.measurement.gait_measurement == EARLIER_GAIT_MEASUREMENT
    result = evaluate_command_tracking_gate(
        evidence.policy,
        thresholds,
        command_config=command_config,
        reference=reference,
        gait_measurement=EARLIER_GAIT_MEASUREMENT if earlier else GAIT_MEASUREMENT,
    )
    rederived = [not reasons for reasons in result.episode_reasons]
    if rederived != list(evidence.policy_success):
        index = next(i for i, (a, b) in enumerate(zip(rederived, evidence.policy_success)) if a != b)
        raise ResultBundleError(
            f"stage {stage} {kind} panel episode {index} (seed {evidence.policy[index].seed}) records "
            f"success={evidence.policy_success[index]} but re-derives success={rederived[index]} under the declared gate"
        )
    if not result.passed:
        raise ResultBundleError(
            f"stage {stage} publication gate fails {kind}, re-derived from {panel_path.name}: "
            + "; ".join(result.failures)
        )
    if earlier:
        warnings.append(
            f"stage {stage} passed under the earlier stride count ({EARLIER_GAIT_MEASUREMENT}), which also counted "
            "strides while the animal was told to stand"
        )


def _check_resolution_panel_seed(resolution_path: Path, *, stage: "int | str", panel_seed_start: int | None) -> None:
    """A frozen ``gate_resolution.json`` must register the declared certification panel (decision D-B17).

    ``decision_procedure.panel_seed_start`` is the seed the resolver froze
    the null panels from and the policy panel is rolled from
    (``harnesses.freeze_recovery_gate``); it must equal the provenance's
    ``certification_panel`` role, and a bundle that declares no such role
    cannot bind it.  Read as plain JSON: the resolution's integrity hash and
    task binding are the recover gate's own checks at judge time.
    """
    try:
        resolution = json.loads(resolution_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ResultBundleError(f"cannot read stage {stage} gate_resolution.json: {exc}") from exc
    procedure = resolution.get("decision_procedure") if isinstance(resolution, Mapping) else None
    recorded = procedure.get("panel_seed_start") if isinstance(procedure, Mapping) else None
    if panel_seed_start is None:
        raise ResultBundleError(
            f"provenance seed_roles must declare certification_panel: stage {stage} holds a frozen "
            f"gate_resolution.json whose panel starts at seed {recorded!r}"
        )
    if _integral(recorded) != panel_seed_start:
        raise ResultBundleError(
            f"stage {stage} gate_resolution.json registers panel_seed_start {recorded!r}, not the "
            f"certification_panel seed {panel_seed_start}"
        )


def _validate_recovery_panel_evidence(
    stage_dir: Path,
    curriculum: Mapping[str, Any],
    *,
    stage: "int | str",
    panel_seed_start: int,
    provenance: Mapping[str, Any],
    model_id: ModelId,
    task_sha256: "str | None",
    stage_summary: Mapping[str, Any],
    selected_reward: float,
    certified_hash: str | None,
    certified_normalization: str | None,
    env_kwargs: Mapping[str, Any],
) -> None:
    """Re-derive a ``recover_quality/v1`` pass from its frozen resolution and policy panel CSV."""
    from ..curriculum.checkpoints import recorded_handoff_choice
    from ..curriculum.gate_resolver import (
        GateResolutionError,
        evaluate_recovery_gate_from_resolution,
        require_gate_resolution,
    )
    from ..recovery_calibration import recovery_spec_conflicts
    from ..recovery_evidence import read_policy_recovery_panel

    kind = RECOVERY_GATE_KIND
    layout = StageLayout(stage_dir)
    resolution_path = layout.file(GATE_RESOLUTION_FILENAME)
    if not resolution_path.is_file():
        raise ResultBundleError(
            f"stage {stage} declares gate_kind {kind!r} but gate_resolution.json is missing, so its frozen null "
            "baselines and capability spec cannot be verified"
        )
    if not task_sha256:
        raise ResultBundleError(
            f"stage {stage} records no task fingerprint, so its frozen {kind} resolution cannot be checked for "
            "staleness"
        )
    try:
        resolution = require_gate_resolution(stage_dir, current_task_sha256=task_sha256)
    except (GateResolutionError, OSError, ValueError, KeyError, TypeError) as exc:
        raise ResultBundleError(f"stage {stage} {kind} gate_resolution.json is invalid: {exc}") from exc

    spec = resolution.get("capability_spec")
    if not isinstance(spec, Mapping):
        raise ResultBundleError(f"stage {stage} gate_resolution.json carries no capability_spec")
    for key in recovery_spec_conflicts(curriculum, spec):
        raise ResultBundleError(
            f"stage {stage} declares {key} = {curriculum[key]!r} but its frozen gate_resolution.json was "
            f"resolved at {spec.get(key)!r}"
        )

    if not certified_hash or not certified_normalization:
        raise ResultBundleError(f"stage {stage} {kind} requires a certified checkpoint and VecNormalize pair")
    horizon = _require_positive_int_horizon(env_kwargs, stage=stage, gate_kind=kind)
    try:
        successes_by_seed = read_policy_recovery_panel(
            stage_dir,
            resolution=resolution,
            checkpoint_sha256=certified_hash,
            normalization_sha256=certified_normalization,
            horizon=horizon,
            panel_seed_start=panel_seed_start,
        )
        count = len(successes_by_seed)
        selection_start = HANDOFF_SELECTION_SEED_START
        choice, problem = recorded_handoff_choice(layout.checkpoints)
        if problem:
            raise GateResolutionError(f"invalid recovery handoff: {problem}")
        if choice is not None:
            selection_start = choice["selection_seed_start"]
            if type(selection_start) is not int or selection_start < 0:
                raise GateResolutionError("invalid recovery selection seed")
            _, ranking = paired_panel_seeds(count, panel_seed_start, selection_start)
            if choice["plan"]["seeds"] != list(ranking):
                raise GateResolutionError(
                    "recovery handoff seeds disagree with the frozen panel size or selection start"
                )
        if collisions := recovery_seed_collisions(provenance, panel_seed_start, count, selection_start):
            raise GateResolutionError("recovery panel is not held out: " + "; ".join(collisions))
        result = evaluate_recovery_gate_from_resolution(
            stage_dir,
            current_task_sha256=task_sha256,
            policy_successes_by_seed=successes_by_seed,
            expected_model_id=model_id,
            expected_resolution_sha256=resolution["resolution_sha256"],
        )
    except (GateResolutionError, OSError, ValueError, KeyError, TypeError) as exc:
        raise ResultBundleError(f"stage {stage} publication gate fails {kind}: {exc}") from exc
    if any(key in stage_summary for key in RECOVERY_SUMMARY_KEYS):
        for key, value in result.measurements(successes_by_seed).items():
            expected = round(value, 4) if value is not None and key not in RECOVERY_COUNTS else value
            if key not in stage_summary or stage_summary[key] != expected or isinstance(stage_summary[key], bool):
                raise ResultBundleError(f"stage {stage} {key} disagrees with the verified recovery panel")
    if not result.passed:
        raise ResultBundleError(
            f"stage {stage} publication gate fails {kind}, re-derived from {RECOVERY_PANEL_CSV}: "
            + "; ".join(result.failures)
        )

    min_avg_reward = curriculum.get("min_avg_reward")
    if min_avg_reward is not None:
        if not isinstance(min_avg_reward, (int, float)) or isinstance(min_avg_reward, bool):
            raise ResultBundleError(f"publication gate threshold min_avg_reward for stage {stage} must be numeric")
        threshold = float(min_avg_reward)
        if not math.isfinite(threshold):
            raise ResultBundleError(f"publication gate threshold min_avg_reward for stage {stage} must be finite")
        if selected_reward < threshold:
            raise ResultBundleError(
                f"stage {stage} publication gate fails {kind} min_avg_reward rail: "
                f"evidence={selected_reward:.6g} threshold={threshold:.6g}"
            )


def evaluation_protocol(provenance: Mapping[str, Any]) -> tuple[int, list[int], int]:
    """Return the episode count, permitted seeds and the seed for the published evaluation."""
    expected_episodes = provenance.get("evaluation_episodes")
    evaluation_seeds = provenance.get("evaluation_seeds")
    if not isinstance(expected_episodes, int) or isinstance(expected_episodes, bool) or expected_episodes <= 0:
        raise ResultBundleError("provenance evaluation_episodes must be a positive integer")
    if not isinstance(evaluation_seeds, list) or not evaluation_seeds:
        raise ResultBundleError("provenance evaluation_seeds must be a non-empty list")
    seed_roles = provenance.get("seed_roles")
    if not isinstance(seed_roles, Mapping):
        raise ResultBundleError("provenance seed_roles must be an object")
    publication_evaluation_seed = seed_roles.get("publication_evaluation")
    if (
        not isinstance(publication_evaluation_seed, int)
        or isinstance(publication_evaluation_seed, bool)
        or publication_evaluation_seed < 0
    ):
        raise ResultBundleError("provenance publication_evaluation seed role must be a non-negative integer")
    if any(isinstance(seed, bool) or not isinstance(seed, int) or seed < 0 for seed in evaluation_seeds):
        raise ResultBundleError("provenance evaluation_seeds must contain non-negative integers")
    return expected_episodes, evaluation_seeds, publication_evaluation_seed


def _metric_map(metrics: Sequence[Metric]) -> dict[str, tuple[str, float]]:
    return {
        metric.summary: (metric.aggregate, {"steps": 0.0501, "count": 0.0}.get(metric.unit, 0.0051))
        for metric in metrics
        if metric.summary is not None and metric.aggregate is not None
    }


def _evaluation_pair_hashes(checkpoint: Path, normalization: Path | None) -> tuple[str, str | None]:
    try:
        return sha256_file(checkpoint), sha256_file(normalization) if normalization is not None else None
    except OSError as exc:
        raise ResultBundleError(f"cannot verify evaluation checkpoint pair: {exc}") from exc


def _course_eligibility(
    model_id: ModelId, config: Mapping[str, Any], protocol: tuple[int, list[int], int]
) -> tuple[bool, ...] | None:
    """Reproduce the publication VecEnv's reset stream, independent of policy or episode length.

    make_env consumes seeded reset 0. eval_policy explicitly resets each
    episode and DummyVecEnv auto-resets after each done, so the measured
    requests are at indices 1, 3, 5, ... for both checkpoint pairs.
    """
    if model_id.species != "allosaurus_fragilis":
        return None
    from ..curriculum.command_evaluation import episode_command_family
    from ..curriculum.command_tracking_gate import CRUISE_FAMILY, command_config_from

    count, _, seed = protocol
    kwargs = config.get("reward_weights")
    if not isinstance(kwargs, Mapping):
        raise ResultBundleError("Allosaurus course eligibility requires the saved environment settings")
    try:
        if kwargs.get("command_mode", "none") == "none":
            return (float(kwargs.get("forward_vel_weight", 0.0)) > 0.0,) * count
        command = command_config_from(kwargs.get("command_config"))
        if command is None:
            raise ValueError("missing command_config")
        return tuple(episode_command_family(command, seed, 2 * i + 1) == CRUISE_FAMILY for i in range(count))
    except (ValueError, TypeError) as exc:
        raise ResultBundleError(f"cannot reconstruct Allosaurus course eligibility: {exc}") from exc


def _bound_evaluation_panel(
    path: Path,
    *,
    stage: int | str,
    label: str,
    protocol: tuple[int, list[int], int],
    pair: tuple[str, str | None],
    task_sha256: str,
    course_eligibility: tuple[bool, ...] | None,
) -> dict[str, Any]:
    """Only return aggregates for the expected task, seed and policy bytes, including the SB3 sidecar."""
    count, seeds, seed = protocol
    values = _evaluation_evidence_aggregates(
        path,
        checkpoint_label=label,
        expected_episodes=count,
        evaluation_seeds=seeds,
        stage=stage,
        course_eligibility=course_eligibility,
    )
    if values["evaluation_seed"] != seed:
        raise ResultBundleError(f"stage {stage} {label} evidence does not use the publication_evaluation seed")
    _require_panel_binding(
        f"stage {stage} {label} evaluation evidence",
        checkpoint_sha256=values["checkpoint_sha256"],
        normalization_sha256=values["normalization_sha256"],
        task_sha256=values["task_sha256"],
        expected_pair=pair,
        expected_task=task_sha256,
        label=label,
    )
    return values


def backfill_evaluation_metrics(
    layout: StageLayout,
    *,
    stage: int | str,
    checkpoint: Path,
    normalization: Path,
    task_sha256: str,
    model_id: ModelId,
    config: Mapping[str, Any],
) -> dict[str, float]:
    """Rebuild publication metrics from each saved panel and its own verified checkpoint pair."""
    from ..run_layout import RunLayout
    from .provenance import load_provenance

    panels = (
        ("selected", layout.file(SELECTED_EVIDENCE_CSV), SELECTED_METRICS),
        ("final", layout.file(FINAL_EVIDENCE_CSV), FINAL_METRICS),
    )
    available = [panel for panel in panels if panel[1].is_file()]
    if not available:
        return {}  # A CLI judgement can have only the gate's dedicated certificate.
    protocol = evaluation_protocol(load_provenance(RunLayout.for_stage(layout.stage_dir).run_dir))
    eligibility = _course_eligibility(model_id, config, protocol)
    result: dict[str, float] = {}
    for label, path, metrics in available:
        paths = (checkpoint, normalization) if label == "selected" else final_evaluation_pair(layout, stage)
        values = _bound_evaluation_panel(
            path,
            stage=stage,
            label=label,
            protocol=protocol,
            pair=_evaluation_pair_hashes(*paths),
            task_sha256=task_sha256,
            course_eligibility=eligibility,
        )
        for metric in metrics:
            if metric.aggregate is not None and values[metric.aggregate] is not None:
                result[metric.source] = values[metric.aggregate]
    return result


def validate_evaluation_evidence(
    run_dir: str | Path,
    summary: Mapping[str, Any],
    provenance: Mapping[str, Any],
    *,
    warnings: list[str] | None = None,
) -> None:
    """Bind selected and terminal-policy episode rows to canonical claims.

    Missing checkpoint identities and contradictions raise. Training-budget
    shortfalls and passes under an earlier stride count go to *warnings* when
    given and are logged otherwise.
    """
    sink = warnings if warnings is not None else []
    run_path = Path(run_dir).resolve()
    selected_checkpoints = provenance.get("selected_checkpoints")
    if not isinstance(selected_checkpoints, Mapping):
        selected_checkpoints = {}
    protocol = evaluation_protocol(provenance)
    jax = provenance.get("backend") == "jax-mjx"
    seed_roles = provenance["seed_roles"]
    # The certification panel's start seed (decision D-B17).  Optional in
    # the provenance — a pre-Phase-B bundle has none — but the evidence it
    # binds (a hold PASS, a frozen recover-gate resolution) then refuses.
    # When declared it is THE registered panel block
    # (``constants.PUBLICATION_SEED_START``): the per-evidence binding below
    # checks the rows against the role, so a role that named another block
    # would let a re-draw on that block certify.
    certification_panel_seed = seed_roles.get("certification_panel")
    if certification_panel_seed is not None and (
        not isinstance(certification_panel_seed, int)
        or isinstance(certification_panel_seed, bool)
        or certification_panel_seed < 0
    ):
        raise ResultBundleError("provenance certification_panel seed role must be a non-negative integer")
    if certification_panel_seed is not None and certification_panel_seed != PUBLICATION_SEED_START:
        raise ResultBundleError(
            f"provenance certification_panel seed role must be the registered panel block start "
            f"{PUBLICATION_SEED_START}, not {certification_panel_seed}"
        )
    stages = summary.get("stages")
    if not isinstance(stages, Mapping):
        raise ResultBundleError("summary stages must be an object")
    # Every stage the summary claims — the optional recover stage included —
    # must be backed by evidence, so the stage set comes from the summary
    # itself, resolved and ordered through the model's stage manifest rather
    # than the historical hardcoded (1, 2, 3).
    from ..result_schema import ResultSchemaError, ordered_stage_entries

    try:
        summary_model_id = ModelId.from_record(summary)
    except ValueError as exc:
        raise ResultBundleError(f"summary does not name its model: {exc}") from exc
    try:
        stage_entries = ordered_stage_entries(
            stages,
            model_id=summary_model_id,
            field="summary stages",
        )
    except ResultSchemaError as exc:
        raise ResultBundleError(str(exc)) from exc
    if not stage_entries:
        raise ResultBundleError("summary records no stages to validate evidence for")

    selected_metric_map = _metric_map(SELECTED_METRICS)
    final_metric_map = _metric_map(FINAL_METRICS)
    for stage_key, stage_entry in stage_entries:
        # `stage` is the manifest reference (legacy int, or the semantic id
        # for recover): what find_stage_dir resolves and messages print.
        stage = stage_entry.reference
        stage_summary = stages.get(stage_key)
        if not isinstance(stage_summary, Mapping):
            raise ResultBundleError(f"summary is missing stage {stage}")
        stage_dir = find_stage_dir(run_path, stage)
        layout = StageLayout(stage_dir)
        # A folder named with the stage's retired id is explained, never read (decision D-D82 (5)).
        if not stage_dir.is_dir() and (note := retired_stage_dir_note(run_path, stage)) is not None:
            raise ResultBundleError(f"stage {stage}: {note}")
        config_path = layout.file(STAGE_CONFIG_FILENAME)
        try:
            config_value = json.loads(config_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise ResultBundleError(f"cannot read publication gate config for stage {stage}: {exc}") from exc
        if not isinstance(config_value, Mapping):
            raise ResultBundleError(f"publication gate config for stage {stage} must be an object")
        run_block = config_value.get("run")
        if run_block is not None and provenance.get("run_kind", CERTIFY) == CERTIFY:
            if not isinstance(run_block, Mapping):
                raise ResultBundleError(f"stage {stage} run must be an object")
            if conflicts := stage_seed_conflicts(run_block, provenance):
                raise ResultBundleError(f"stage {stage} " + "; ".join(conflicts))
        task_sha256 = evaluation_task_sha256(config_value, stage=stage)
        eligibility = _course_eligibility(summary_model_id, config_value, protocol)
        # Publication hashes the selected files into provenance and the audit verifies those
        # files independently. A missing record must never turn this comparison off.
        certified = _stage_mapping_entry(selected_checkpoints, stage_entry, stage_key, model_id=summary_model_id)
        if not isinstance(certified, Mapping) or not is_sha256_digest(certified.get("model_hash")):
            raise ResultBundleError(f"stage {stage} provenance has no valid selected checkpoint hash")
        certified_hash = certified["model_hash"]
        certified_normalization = certified.get("normalization_hash")
        if not jax and not is_sha256_digest(certified_normalization):
            raise ResultBundleError(f"stage {stage} provenance has no valid selected normalization hash")
        selected_aggregates = _bound_evaluation_panel(
            layout.file(SELECTED_EVIDENCE_CSV),
            stage=stage,
            label="selected",
            protocol=protocol,
            task_sha256=task_sha256,
            pair=(certified_hash, certified_normalization),
            course_eligibility=eligibility,
        )
        _compare_evaluation_aggregates(
            stage_summary,
            selected_aggregates,
            stage=stage,
            label="selected",
            metric_map=selected_metric_map,
        )
        deliverables = provenance.get("deliverables")
        deliverable = _stage_mapping_entry(
            deliverables if isinstance(deliverables, Mapping) else None,
            stage_entry,
            stage_key,
            model_id=summary_model_id,
        )
        judgement = resolve_judgement(
            stage_dir,
            run_dir=run_path,
            model_id=summary_model_id,
            entry=stage_entry,
            config=config_value,
            claim=stage_summary,
            require_snapshot=layout.structured,
            passed=stage_summary.get("stage_passed") is True,
            selected=certified,
            deliverable=deliverable if isinstance(deliverable, Mapping) else None,
        )
        if layout.structured and not judgement.fields.keys() <= stage_summary.keys():
            raise ResultBundleError(f"stage {stage} summary is missing the recorded gate identity")
        curriculum = judgement.curriculum
        _check_stage_training_record(
            stage_dir,
            stage=stage,
            stage_summary=stage_summary,
            config_value=config_value,
            warnings=sink,
        )
        # A stage whose gate this evidence file cannot express must NOT be
        # certified on whichever thresholds happen to be checkable.
        #
        # ``hold_quality/v1`` carries ``min_avg_reward`` only as a rail --
        # deliberately set below the zero-action statue, which clears it by
        # 68% -- and states its real criteria as a full-horizon fraction and
        # two ceilings on unsupported duty. ``evaluation_selected.csv`` has
        # ``reward`` and ``length`` but no duty column, so evaluating the four
        # legacy thresholds here would certify the stage on the rail alone:
        # exactly the "a statue clears this gate" failure the hold gate was
        # introduced to remove, reappearing in the publication path.
        #
        # So the criteria are re-derived from the panel's own per-episode
        # evidence instead. This used to be a flat refusal, which was the
        # right call while no duty evidence was persisted -- and which also
        # made the stage-1 milestone unreachable: a run that genuinely
        # cleared the hold gate trained all three stages and then failed
        # at bundle finalisation. Observed on run 20260803_012355, whose
        # collected_results.csv and artifact_manifest.json stop at stage 2
        # while stage 3's own artifacts were written in full.
        gate_kind = curriculum.get("gate_kind")
        # A none/v1 stage (the recover pilot) has no criteria to re-derive,
        # but its verdict is still bound: the placeholder gate REFUSES to
        # pass, so a summary claiming stage_passed=True beside it is a
        # laundered pass — exactly the recorded-verdict-contradicts-evidence
        # shape this validator exists to reject.
        if gate_kind == "none/v1" and stage_summary.get("stage_passed") is True:
            raise ResultBundleError(
                f"stage {stage} declares gate_kind none/v1, a non-advancing pilot that never "
                "passes, but the summary records stage_passed=true"
            )
        # Defence in depth beside the schema's own rule: a deliverable the
        # provenance calls certified must have a recorded pass; a failed
        # node is bound to its evidence but never certified.
        if (
            isinstance(deliverable, Mapping)
            and deliverable.get("certified") is True
            and stage_summary.get("stage_passed") is not True
        ):
            raise ResultBundleError(
                f"stage {stage} is recorded as a certified deliverable, but the summary records "
                f"stage_passed={stage_summary.get('stage_passed')!r}"
            )
        # Threshold enforcement is verdict-aware (schema v4): a recorded PASS
        # must be reproducible from the evidence — that is what certifies
        # it — while a recorded failure is bound to its evidence above and
        # below but is not required to fail again here (a criterion such as
        # required_consecutive or the recover gate's paired null is not
        # re-derivable from these files), and can never be certified.  A
        # failed hold stage therefore needs no panel file.
        recorded_pass = stage_summary.get("stage_passed") is True
        # A frozen recover-gate resolution (``gate_resolution.json``) registers
        # the panel it was judged on; its start seed must be the declared
        # certification panel (D-B17), whatever the recorded verdict.
        resolution_path = layout.file(GATE_RESOLUTION_FILENAME)
        if resolution_path.is_file():
            _check_resolution_panel_seed(resolution_path, stage=stage, panel_seed_start=certification_panel_seed)
        if recorded_pass and gate_kind == STANCE_GATE_KIND:
            # The hold criteria REPLACE the legacy threshold loop below
            # rather than joining it: applying `min_avg_reward` here as if it
            # were the gate is the reading this kind exists to reject, and
            # `evaluate_stance_gate` already checks it as a rail against the
            # same panel. Only this block is hold-specific -- the
            # final-checkpoint evidence below is validated for every stage.
            # The panel is bound to the certification_panel role, which a
            # hold PASS therefore cannot be published without (D-B17).
            if certification_panel_seed is None:
                raise ResultBundleError(
                    f"provenance seed_roles must declare certification_panel for a {STANCE_GATE_KIND} pass "
                    f"(stage {stage}): the hold panel rows are bound to that seed block"
                )
            _validate_stance_panel_evidence(
                layout.file(HOLD_PANEL_CSV),
                curriculum,
                # `save_stage_config` names the env block `reward_weights`;
                # `env_kwargs` is the in-memory name the same dict carries.
                env_kwargs=config_value.get("reward_weights", config_value.get("env_kwargs", {})),
                stage=stage,
                certified_hash=certified_hash,
                certified_normalization=certified_normalization,
                task_sha256=task_sha256,
                panel_seed_start=certification_panel_seed,
            )
        elif recorded_pass and gate_kind == STANCE_GATE_V2_KIND:
            # The floor-truth hold gate (D-D23) is re-derived from the
            # panel's own per-episode rows, bound to the certification panel
            # seeds AND to the certified handoff pair -- it REPLACES the
            # legacy loop below exactly as the v1 arm does, because that loop
            # would publish a v2 stage on min_avg_reward, the rail the statue
            # clears.
            if certification_panel_seed is None:
                raise ResultBundleError(
                    f"provenance seed_roles must declare certification_panel for a {STANCE_GATE_V2_KIND} pass "
                    f"(stage {stage}): the hold panel rows are bound to that seed block"
                )
            _validate_stance_v2_panel_evidence(
                layout.file(HOLD_PANEL_CSV),
                curriculum,
                env_kwargs=config_value.get("reward_weights", config_value.get("env_kwargs", {})),
                stage_summary=stage_summary,
                stage=stage,
                panel_seed_start=certification_panel_seed,
                certified_hash=certified_hash,
                certified_normalization=certified_normalization,
                model_id=summary_model_id,
                # The task the stage ran: the fingerprint snapshot
                # save_stage_config writes into stage_config.json beside
                # task_fingerprint.json (the pair the judge reads).
                task_sha256=task_sha256,
            )
        elif recorded_pass and gate_kind == STANCE_HEADING_GATE_KIND:
            # The six-heading certificate (D-D32) is re-derived from its grid
            # CSV -- every (seed, heading) row, the statue rows each heading is
            # judged against, and the stamps that bind them to the certified
            # pair, the task, the measurement and the gate -- and REPLACES the
            # legacy loop below like the v2 arm.  Never the yaw-zero panel.
            if certification_panel_seed is None:
                raise ResultBundleError(
                    f"provenance seed_roles must declare certification_panel for a {STANCE_HEADING_GATE_KIND} pass "
                    f"(stage {stage}): the certificate's rows are bound to that seed block"
                )
            _validate_stance_heading_panel_evidence(
                layout.file(STANCE_HEADING_PANEL_CSV),
                curriculum,
                env_kwargs=config_value.get("reward_weights", config_value.get("env_kwargs", {})),
                stage_summary=stage_summary,
                stage=stage,
                panel_seed_start=certification_panel_seed,
                certified_hash=certified_hash,
                certified_normalization=certified_normalization,
                model_id=summary_model_id,
                task_sha256=task_sha256,
            )
        elif recorded_pass and gate_kind == COMMAND_TRACKING_GATE_KIND:
            # command_tracking/v1 (D-D61) is re-derived from its panel CSV --
            # every episode record, bound to the certified pair, the task,
            # the gate, the stage's command and its panel plan -- and REPLACES
            # the legacy loop below like the hold arms.
            if certification_panel_seed is None:
                raise ResultBundleError(
                    f"provenance seed_roles must declare certification_panel for a {COMMAND_TRACKING_GATE_KIND} pass "
                    f"(stage {stage}): the command panel's rows are bound to that seed block"
                )
            _validate_command_tracking_panel_evidence(
                layout.file(COMMAND_TRACKING_PANEL_CSV),
                curriculum,
                warnings=sink,
                provenance=provenance,
                env_kwargs=config_value.get("reward_weights", config_value.get("env_kwargs", {})),
                stage=stage,
                panel_seed_start=certification_panel_seed,
                certified_hash=certified_hash,
                certified_normalization=certified_normalization,
                task_sha256=task_sha256,
                parent_checkpoint_sha256=(
                    run_block.get("parent_checkpoint_sha256") if isinstance(run_block, Mapping) else None
                ),
            )
        elif recorded_pass and gate_kind == RECOVERY_GATE_KIND:
            # recover_quality/v1 is re-derived from its frozen gate_resolution.json
            # and pushed-panel policy CSV rather than falling through to the
            # reward-and-length rail below.
            if certification_panel_seed is None:
                raise ResultBundleError(
                    f"provenance seed_roles must declare certification_panel for a {RECOVERY_GATE_KIND} pass "
                    f"(stage {stage}): the recovery panel rows are bound to that seed block"
                )
            _validate_recovery_panel_evidence(
                stage_dir,
                curriculum,
                stage=stage,
                provenance=provenance,
                panel_seed_start=certification_panel_seed,
                model_id=summary_model_id,
                task_sha256=task_sha256,
                stage_summary=stage_summary,
                selected_reward=float(selected_aggregates["reward"]),
                certified_hash=certified_hash,
                certified_normalization=certified_normalization,
                env_kwargs=config_value.get("reward_weights", config_value.get("env_kwargs", {})),
            )
        elif recorded_pass and gate_kind not in (None, "reward_and_length/v1"):
            raise ResultBundleError(
                f"stage {stage} declares unrecognized gate_kind {gate_kind!r}: publication evidence validation "
                "fails closed rather than falling back to reward-and-length thresholds"
            )
        elif recorded_pass:
            publication_thresholds = {
                "min_avg_reward": "reward",
                "min_avg_episode_length": "episode_length",
                "min_avg_forward_vel": "forward_vel",
            }
            for threshold_name, aggregate_name in publication_thresholds.items():
                threshold_value = curriculum.get(threshold_name)
                if threshold_value is None:
                    continue
                if not isinstance(threshold_value, (int, float)) or isinstance(threshold_value, bool):
                    raise ResultBundleError(
                        f"publication gate threshold {threshold_name} for stage {stage} must be numeric"
                    )
                threshold = float(threshold_value)
                if not math.isfinite(threshold):
                    raise ResultBundleError(
                        f"publication gate threshold {threshold_name} for stage {stage} must be finite"
                    )
                actual = selected_aggregates[aggregate_name]
                if actual < threshold:
                    raise ResultBundleError(
                        f"stage {stage} publication gate fails {threshold_name}: "
                        f"evidence={actual:.6g} threshold={threshold:.6g}"
                    )
        final_aggregates = _bound_evaluation_panel(
            layout.file(FINAL_EVIDENCE_CSV),
            stage=stage,
            label="final",
            protocol=protocol,
            task_sha256=task_sha256,
            pair=_evaluation_pair_hashes(*final_evaluation_pair(layout, stage, jax=jax)),
            course_eligibility=eligibility,
        )
        _compare_evaluation_aggregates(
            stage_summary,
            final_aggregates,
            stage=stage,
            label="final",
            metric_map=final_metric_map,
        )
    if warnings is None:
        for message in sink:
            _logger.warning(message)
