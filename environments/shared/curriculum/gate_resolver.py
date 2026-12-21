"""Freeze recovery thresholds, null panels and the decision procedure in one hashed record.

A missing or stale resolution blocks advancement. Certification pairs the policy
with the recorded null outcomes on identical seeds. Selection uses separate draws.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from pathlib import Path
from typing import TYPE_CHECKING, Any, Mapping

from ..model_id import ModelId
from ..run_layout import GATE_RESOLUTION_FILENAME, STAGE_CONFIG_FILENAME, stage_file
from .recovery_gate import (
    PAIRED_BOUND_METHOD,
    RecoveryGateResult,
    RecoveryGateThresholds,
    RecoveryPanel,
    binomial_ucb,
    evaluate_recovery_gate,
)

#: v2 (decision D-D33): the resolution names its model by ``species`` and
#: ``embodiment`` (from the task fingerprint, v3).  A v1 resolution is refused.
GATE_RESOLUTION_SCHEMA = "mesozoic.gate-resolution/v2"
REQUIRED_PAIRED_NULLS = ("zero_action", "brace")

if TYPE_CHECKING:
    from ..recovery_calibration import RecoveryCalibration


class GateResolutionError(RuntimeError):
    """The gate cannot be evaluated: no resolution, or a stale one."""


def _validate_panel(outcomes: Mapping[int, bool]) -> None:
    """Pair only nonnegative integer seeds and literal boolean outcomes."""
    if not isinstance(outcomes, Mapping) or any(
        type(seed) is not int or seed < 0 or type(success) is not bool for seed, success in outcomes.items()
    ):
        raise GateResolutionError("paired outcomes require integer seeds and boolean successes")


def _paired_differences(policy: Mapping[int, bool], null: Mapping[int, bool], *, frozen: bool) -> tuple[float, ...]:
    _validate_panel(policy)
    _validate_panel(null)
    if set(policy) != set(null):
        mismatch = (
            "policy panel seeds do not match the frozen null panel seeds" if frozen else "selection seeds do not pair"
        )
        raise GateResolutionError(
            f"{mismatch}: policy-only {sorted(set(policy) - set(null))}, null-only {sorted(set(null) - set(policy))}"
        )
    return tuple(float(policy[seed]) - float(null[seed]) for seed in sorted(policy))


def _null_manifest_entry(evidence: Any) -> dict[str, Any]:
    """Summarize one null controller's frozen panel.

    ``evidence`` is a ``RecoveryPanelEvidence``; recorded per seed so the
    paired criterion can align against it later, with the exact one-sided
    95% upper bound as the headline (a null that never succeeded is bounded,
    not zero — the split plan's 0/40 → 7.216%).
    """
    outcomes = evidence.successes_by_seed()
    _validate_panel(outcomes)
    if len(outcomes) != len(evidence.episodes):
        raise GateResolutionError("the frozen null panel repeats a seed")
    successes_by_seed = {str(seed): success for seed, success in sorted(outcomes.items())}
    n = len(successes_by_seed)
    successes = sum(1 for outcome in successes_by_seed.values() if outcome)
    return {
        "controller_id": evidence.controller_id,
        "n_episodes": n,
        "n_successes": successes,
        "success_ucb95": binomial_ucb(successes, n) if n else None,
        "successes_by_seed": successes_by_seed,
        "safe_set": dict(evidence.safe_set),
    }


def build_gate_resolution(
    *,
    task_fingerprint: Mapping[str, Any],
    thresholds: RecoveryGateThresholds,
    null_evidence: Mapping[str, Any],
    panel_seed_start: int,
    evaluation_spec: Mapping[str, Any] | None = None,
    null_provenance: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Freeze spec, nulls, and procedure into one hashed record."""
    payload: dict[str, Any] = {
        "schema": GATE_RESOLUTION_SCHEMA,
        "task_sha256": task_fingerprint["task_sha256"],
        "capability_spec": {
            "gate_kind": "recover_quality/v1",
            "min_recovery_success_lcb": thresholds.min_recovery_success_lcb,
            "recovery_t_recover_steps": thresholds.t_recover_steps,
            "recovery_dwell_steps": thresholds.dwell_steps,
            "min_eval_episodes": thresholds.min_eval_episodes,
            "min_paired_success_delta_lcb": thresholds.min_paired_success_delta_lcb,
        },
        "null_manifest": {
            controller_id: _null_manifest_entry(evidence) for controller_id, evidence in sorted(null_evidence.items())
        },
        "decision_procedure": {
            "success_bound": "clopper-pearson one-sided LCB, alpha 0.05",
            "paired_bound": PAIRED_BOUND_METHOD,
            "panel_seed_start": panel_seed_start,
            "pairing": "identical seeds imply identical push schedules (schedule PRF)",
        },
    }
    # The full judgeable schedule comes from reset, before the null can fall.
    # A policy cannot omit a late failed shove by editing both outcome CSVs.
    for controller, evidence in null_evidence.items():
        panel = _frozen_outcomes(payload, controller)
        if set(evidence.schedules) != set(panel) or any(not pushes for pushes in evidence.schedules.values()):
            raise GateResolutionError(f"frozen null {controller!r} requires a push schedule for each seed")
        schedules = {str(seed): [asdict(push) for push in pushes] for seed, pushes in evidence.schedules.items()}
        if payload.setdefault("push_schedules_by_seed", schedules) != schedules:
            raise GateResolutionError("frozen recovery nulls disagree on push schedules")
    if "species" in task_fingerprint or "embodiment" in task_fingerprint:
        # The resolution names its model whole, as the fingerprint does (decision D-D33).
        try:
            payload.update(ModelId.from_record(task_fingerprint).record())
        except ValueError as exc:
            raise GateResolutionError(f"the task fingerprint does not name its model: {exc}") from exc
    # Historical and diagnostic records can still be inspected. Certification
    # always requires the complete calibration and both measured nulls.
    if evaluation_spec is not None:
        payload["evaluation_spec"] = dict(evaluation_spec)
    if null_provenance is not None:
        # Config loading restores range tuples for constructors. Freeze their
        # JSON representation so strict write/read equality remains meaningful.
        payload["null_provenance"] = json.loads(json.dumps(dict(null_provenance), allow_nan=False))
    digest = hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    ).hexdigest()
    payload["resolution_sha256"] = f"sha256:{digest}"
    return payload


def write_gate_resolution(stage_dir: "str | Path", resolution: Mapping[str, Any]) -> Path:
    """Atomically persist ``gate_resolution.json`` in the stage directory.

    Through ``file_io``, whose temp file is dot-named, so one a crash strands
    is discarded by the result-bundle manifest rather than hashed into it
    (a fixed ``gate_resolution.json.tmp`` used to be; CU-3).
    """
    from ..file_io import atomic_write_json

    return atomic_write_json(stage_file(stage_dir, GATE_RESOLUTION_FILENAME), dict(resolution), sort_keys=True)


def require_gate_resolution(stage_dir: "str | Path", *, current_task_sha256: str) -> dict[str, Any]:
    """Load the stage's resolution, blocking on absence or staleness."""
    path = stage_file(stage_dir, GATE_RESOLUTION_FILENAME)
    if not path.is_file():
        raise GateResolutionError(
            f"no gate_resolution.json in {stage_dir}: the null baselines have not been measured "
            "and frozen for this task, so the gate cannot advance anything (missing baselines "
            "block, they are never skipped)"
        )
    resolution: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(resolution, dict):
        raise GateResolutionError(f"{path} must contain a frozen resolution object")
    if resolution.get("schema") != GATE_RESOLUTION_SCHEMA:
        raise GateResolutionError(
            f"{path} declares schema {resolution.get('schema')!r}; expected {GATE_RESOLUTION_SCHEMA!r}"
        )
    recorded_digest = resolution.get("resolution_sha256")
    payload = {key: value for key, value in resolution.items() if key != "resolution_sha256"}
    expected_digest = (
        "sha256:"
        + hashlib.sha256(
            json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
        ).hexdigest()
    )
    if recorded_digest != expected_digest:
        raise GateResolutionError(
            f"{path} fails its own integrity hash (recorded {recorded_digest}, recomputed "
            f"{expected_digest}): the frozen record was edited after resolution. Re-resolve "
            "instead of trusting it."
        )
    recorded_sha = resolution.get("task_sha256")
    if recorded_sha != current_task_sha256:
        raise GateResolutionError(
            f"{path} was resolved for task {recorded_sha}, but the current task is "
            f"{current_task_sha256}: the frozen null baselines describe a different task "
            "(changed config, plant, backend, or schedule implementation). Recalibrate — "
            "re-measure the null panels under the current task — instead of proceeding."
        )
    procedure = resolution.get("decision_procedure")
    if not isinstance(procedure, Mapping) or procedure.get("paired_bound") != PAIRED_BOUND_METHOD:
        raise GateResolutionError(f"{path} requires {PAIRED_BOUND_METHOD}. Re-freeze the paired nulls.")
    return resolution


def thresholds_from_resolution(resolution: Mapping[str, Any]) -> RecoveryGateThresholds:
    spec = resolution["capability_spec"]
    return RecoveryGateThresholds(
        min_recovery_success_lcb=float(spec["min_recovery_success_lcb"]),
        t_recover_steps=int(spec["recovery_t_recover_steps"]),
        dwell_steps=int(spec["recovery_dwell_steps"]),
        min_eval_episodes=int(spec["min_eval_episodes"]),
        min_paired_success_delta_lcb=(
            None if spec.get("min_paired_success_delta_lcb") is None else float(spec["min_paired_success_delta_lcb"])
        ),
    )


def _frozen_outcomes(resolution: Mapping[str, Any], controller: str) -> dict[int, bool]:
    """Verify the frozen panel's registered seed block, controller and aggregate counts."""
    manifest = resolution.get("null_manifest")
    if not isinstance(manifest, Mapping) or not isinstance(entry := manifest.get(controller), Mapping):
        raise GateResolutionError(f"null controller {controller!r} is not in the frozen null manifest")
    if entry.get("controller_id") != controller:
        raise GateResolutionError(f"frozen null controller_id does not match {controller!r}")
    procedure = resolution.get("decision_procedure")
    start = procedure.get("panel_seed_start") if isinstance(procedure, Mapping) else None
    outcomes = entry.get("successes_by_seed")
    if type(start) is not int or start < 0 or not isinstance(outcomes, Mapping) or not outcomes:
        raise GateResolutionError(f"missing seed block for frozen null {controller!r}")
    seeds = range(start, start + len(outcomes))
    if set(outcomes) != {str(seed) for seed in seeds}:
        raise GateResolutionError(f"frozen null {controller!r} seeds do not match its registered block")
    panel = {seed: outcomes[str(seed)] for seed in seeds}
    _validate_panel(panel)
    n, k = len(panel), sum(panel.values())
    if (
        type(entry.get("n_episodes")) is not int
        or entry["n_episodes"] != n
        or type(entry.get("n_successes")) is not int
        or entry["n_successes"] != k
        or entry.get("success_ucb95") != binomial_ucb(k, n)
    ):
        raise GateResolutionError(f"frozen null {controller!r} aggregates disagree with successes_by_seed")
    return panel


def paired_differences_from_resolution(
    resolution: Mapping[str, Any],
    policy_successes_by_seed: Mapping[int, bool],
    *,
    null_controller_id: str,
) -> tuple[float, ...]:
    """Per-seed policy-minus-null differences against the FROZEN null panel."""
    return _paired_differences(policy_successes_by_seed, _frozen_outcomes(resolution, null_controller_id), frozen=True)


def required_paired_nulls(judge: object, *, source: str | Path = "evaluation_spec") -> tuple[str, ...]:
    """Both calibration profiles and frozen judges require the statue and the quiet Hold brace."""
    if not isinstance(judge, Mapping):
        raise GateResolutionError("missing recovery evaluation_spec; re-freeze under a current calibration")
    required = judge.get("required_paired_nulls")
    if (
        not isinstance(required, list)
        or len(required) != len(REQUIRED_PAIRED_NULLS)
        or not all(isinstance(name, str) for name in required)
        or set(required) != set(REQUIRED_PAIRED_NULLS)
    ):
        raise GateResolutionError(f"{source} must require unique zero_action and brace paired nulls")
    return tuple(required)


def _named_model(record: Mapping[str, Any], *, source: str) -> ModelId | None:
    """The model *record* names, ``None`` when it names none; half an identity is refused (decision D-D33)."""
    if "species" not in record and "embodiment" not in record:
        return None
    try:
        return ModelId.from_record(record)
    except ValueError as exc:
        raise GateResolutionError(f"{source} does not name its model: {exc}") from exc


def _resolution_model_id(
    resolution: Mapping[str, Any], stage_dir: str | Path | None, expected_model_id: ModelId | None
) -> ModelId | None:
    """Resolve the model from explicit context and hashed or task-bound records."""
    identities = {expected_model_id} if expected_model_id is not None else set()
    judge = resolution.get("evaluation_spec")
    for source, record in (("the gate resolution", resolution), ("the frozen evaluation_spec", judge)):
        if isinstance(record, Mapping) and (named := _named_model(record, source=source)) is not None:
            identities.add(named)
    if stage_dir is not None:
        for name in ("task_fingerprint.json", STAGE_CONFIG_FILENAME):
            path = stage_file(stage_dir, name)
            if not path.is_file():
                continue
            try:
                record = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError) as exc:
                raise GateResolutionError(f"cannot verify the recovery model from {path}: {exc}") from exc
            if name == STAGE_CONFIG_FILENAME and isinstance(record, Mapping):
                record = record.get("task_fingerprint")
            if isinstance(record, Mapping) and record.get("task_sha256") == resolution.get("task_sha256"):
                named = _named_model(record, source=str(path))
                if named is not None:
                    identities.add(named)
    if len(identities) > 1:
        raise GateResolutionError(
            f"the recovery model disagrees across records: {', '.join(str(model_id) for model_id in sorted(identities))}"
        )
    return next(iter(identities)) if identities else None


def validate_current_recovery_judge(
    resolution: Mapping[str, Any], *, stage_dir: str | Path | None = None, expected_model_id: ModelId | None = None
) -> tuple[RecoveryCalibration, dict[str, dict[int, bool]]]:
    """Return the current calibration and checked null outcomes for this evaluation."""
    from ..recovery_calibration import frozen_calibration
    from ..recovery_evidence import verified_schedules

    judge = resolution.get("evaluation_spec")
    if not isinstance(judge, Mapping):
        raise GateResolutionError("missing recovery evaluation_spec; re-freeze under a current calibration")
    model_id = _resolution_model_id(resolution, stage_dir, expected_model_id)
    if model_id is None or _named_model(judge, source="the frozen evaluation_spec") is None:
        raise GateResolutionError("frozen recovery evaluation_spec has no model identity")
    calibration = frozen_calibration(model_id, stage_dir, resolution)
    if judge != calibration.evaluation_spec():
        raise GateResolutionError("frozen recovery evaluation_spec differs from the current calibration; re-freeze")
    if resolution.get("capability_spec") != calibration.profile["capability_spec"]:
        raise GateResolutionError("frozen recovery capability_spec differs from the current calibration; re-freeze")
    if resolution.get("task_sha256") != calibration.profile["task_sha256"]:
        raise GateResolutionError("frozen recovery task differs from the current calibration; re-freeze")
    nulls = {}
    for controller_id in required_paired_nulls(judge):
        nulls[controller_id] = _frozen_outcomes(resolution, controller_id)
        entry = resolution["null_manifest"][controller_id]
        if entry.get("safe_set") != calibration.safe_set:
            raise GateResolutionError(
                f"frozen null {controller_id!r} was measured under a different safe set; re-freeze"
            )
    start = resolution["decision_procedure"]["panel_seed_start"]
    count = len(nulls["zero_action"])
    try:
        verified_schedules(resolution, range(start, start + count), dwell_steps=calibration.thresholds.dwell_steps)
    except (TypeError, ValueError, KeyError) as exc:
        raise GateResolutionError(f"invalid frozen recovery schedules: {exc}") from exc
    return calibration, nulls


def evaluate_recovery_gate_from_resolution(
    stage_dir: "str | Path",
    *,
    current_task_sha256: str,
    policy_successes_by_seed: Mapping[int, bool],
    expected_model_id: ModelId | None = None,
    expected_resolution_sha256: str | None = None,
):
    """Judge the trained policy against the frozen paired nulls for this task."""
    resolution = require_gate_resolution(stage_dir, current_task_sha256=current_task_sha256)
    if expected_resolution_sha256 is not None and resolution["resolution_sha256"] != expected_resolution_sha256:
        raise GateResolutionError("the frozen resolution changed while checking the recovery evidence")
    _, nulls = validate_current_recovery_judge(resolution, stage_dir=stage_dir, expected_model_id=expected_model_id)
    return _evaluate_recovery_comparisons(resolution, policy_successes_by_seed, nulls, frozen=True)


def evaluate_recovery_selection(
    resolution: Mapping[str, Any],
    policy_successes_by_seed: Mapping[int, bool],
    null_successes_by_controller: Mapping[str, Mapping[int, bool]],
):
    """Rank candidates using the same comparisons on separate selection seeds."""
    return _evaluate_recovery_comparisons(
        resolution, policy_successes_by_seed, null_successes_by_controller, frozen=False
    )


def _evaluate_recovery_comparisons(
    resolution: Mapping[str, Any],
    policy_successes_by_seed: Mapping[int, bool],
    nulls: Mapping[str, Mapping[int, bool]],
    *,
    frozen: bool,
) -> RecoveryGateResult:
    thresholds = thresholds_from_resolution(resolution)
    if thresholds.min_paired_success_delta_lcb is None:
        raise GateResolutionError("the calibrated recovery comparison family requires a paired success threshold")
    _validate_panel(policy_successes_by_seed)
    outcomes = tuple(outcome for _seed, outcome in sorted(policy_successes_by_seed.items()))
    results: list[tuple[str, RecoveryGateResult]] = []
    for controller_id in required_paired_nulls(resolution.get("evaluation_spec")):
        null_by_seed = nulls.get(controller_id)
        if null_by_seed is None:
            raise GateResolutionError(
                f"required paired null {controller_id!r} was not rolled on the selection panel ({sorted(nulls)})"
            )
        paired = _paired_differences(policy_successes_by_seed, null_by_seed, frozen=frozen)
        results.append(
            (controller_id, evaluate_recovery_gate(RecoveryPanel(outcomes, paired_null_differences=paired), thresholds))
        )
    return _combined_null_results(results)


def _combined_null_results(results: "list[tuple[str, RecoveryGateResult]]") -> RecoveryGateResult:
    """One verdict over the comparison family: every null's result must pass, and the paired bound is the minimum."""
    first = results[0][1]
    paired_bounds = [result.paired_delta_lcb for _, result in results if result.paired_delta_lcb is not None]
    return RecoveryGateResult(
        passed=all(result.passed for _, result in results),
        failures=tuple(
            f"{controller_id}: {failure}" for controller_id, result in results for failure in result.failures
        ),
        success_fraction=first.success_fraction,
        success_lcb=first.success_lcb,
        paired_delta_lcb=min(paired_bounds) if paired_bounds else None,
    )
