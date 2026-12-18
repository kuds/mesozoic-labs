"""The gate resolver: frozen, atomic gate resolution (stage 1b, W5).

STAGE1_SPLIT_PLAN §5: before a stage whose gate compares against measured
null baselines may advance anything, three things are frozen together into
one atomic artifact — the **capability spec** (the gate kind and its
thresholds, normative), the **null manifest** (each null controller's
measured panel on the registered seeds, evidential), and the **decision
procedure** (which statistics, at what level, on what panel sizes,
predeclared).  ``gate_resolution.json`` is that artifact.

The enforcement rules are the module's whole point, and every one fails
closed:

* **Missing resolution blocks advancement.**  "We have not measured the
  nulls" is a blocked gate, never a skipped criterion.
* **A stale resolution blocks advancement.**  The resolution records the
  task fingerprint it was measured under; a different current fingerprint
  (changed config, plant, backend, schedule implementation) means every
  frozen baseline describes a different task, and the error demands
  recalibration rather than proceeding.
* **The paired criterion consumes the frozen panel, not a fresh roll.**
  ``paired_differences_from_resolution`` aligns the policy's per-seed
  outcomes against the null manifest's recorded per-seed outcomes, so the
  gate's superiority claim always references baselines that were measured
  once, on declared seeds, and cannot drift between evaluations.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any, Mapping

from ..model_id import ModelId
from ..run_layout import GATE_RESOLUTION_FILENAME, STAGE_CONFIG_FILENAME, stage_file
from .recovery_gate import (
    RecoveryGateResult,
    RecoveryGateThresholds,
    RecoveryPanel,
    binomial_ucb,
    evaluate_recovery_gate,
)

#: v2 (decision D-D33): the resolution names its model by ``species`` and
#: ``embodiment`` (from the task fingerprint, v3).  A v1 resolution is refused.
GATE_RESOLUTION_SCHEMA = "mesozoic.gate-resolution/v2"

#: The one model whose recover gate may still run on the historical legacy
#: judge (no ``evaluation_spec``): the anatomical T-Rex, which has no recovery
#: calibration file.  Every other model needs a current frozen calibration.
#: :mod:`environments.shared.harnesses.freeze_recovery_gate` reads the same
#: constant (decision D-D33 made explicit this rule, which both modules had
#: keyed to the retired T-Rex species ID).
LEGACY_RECOVERY_JUDGE_MODEL_ID = ModelId("tyrannosaurus_rex", "anatomical")


class GateResolutionError(RuntimeError):
    """The gate cannot be evaluated: no resolution, or a stale one."""


def _null_manifest_entry(evidence: Any) -> dict[str, Any]:
    """Summarize one null controller's frozen panel.

    ``evidence`` is a ``RecoveryPanelEvidence``; recorded per seed so the
    paired criterion can align against it later, with the exact one-sided
    95% upper bound as the headline (a null that never succeeded is bounded,
    not zero — the split plan's 0/40 → 7.216%).
    """
    successes_by_seed = {str(seed): bool(success) for seed, success in sorted(evidence.successes_by_seed().items())}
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
            "paired_bound": "student-t one-sided LCB on per-seed differences, alpha 0.05",
            "panel_seed_start": panel_seed_start,
            "pairing": "identical seeds imply identical push schedules (schedule PRF)",
        },
    }
    # The full judgeable schedule comes from reset, before the null can fall.
    # A policy cannot omit a late failed shove by editing both outcome CSVs.
    for evidence in null_evidence.values():
        if evidence.schedules:
            schedules = {str(seed): [asdict(push) for push in pushes] for seed, pushes in evidence.schedules.items()}
            if payload.setdefault("push_schedules_by_seed", schedules) != schedules:
                raise GateResolutionError("frozen recovery nulls disagree on push schedules")
    if "species" in task_fingerprint or "embodiment" in task_fingerprint:
        # The resolution names its model whole, as the fingerprint does (decision D-D33).
        try:
            payload.update(ModelId.from_record(task_fingerprint).record())
        except ValueError as exc:
            raise GateResolutionError(f"the task fingerprint does not name its model: {exc}") from exc
    # Optional for historical T-Rex records. New models freeze the complete
    # judge identity, including the formerly unrecorded height reference and
    # control clock, inside the same integrity hash as their null outcomes.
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


def paired_differences_from_resolution(
    resolution: Mapping[str, Any],
    policy_successes_by_seed: Mapping[int, bool],
    *,
    null_controller_id: str,
) -> tuple[float, ...]:
    """Per-seed policy-minus-null differences against the FROZEN null panel."""
    manifest = resolution.get("null_manifest", {})
    if null_controller_id not in manifest:
        raise GateResolutionError(
            f"null controller {null_controller_id!r} is not in the frozen null manifest "
            f"({sorted(manifest)}); the paired criterion cannot be evaluated against it"
        )
    null_by_seed = {
        int(seed): bool(outcome) for seed, outcome in manifest[null_controller_id]["successes_by_seed"].items()
    }
    if set(null_by_seed) != set(policy_successes_by_seed):
        raise GateResolutionError(
            "policy panel seeds do not match the frozen null panel seeds: "
            f"policy-only {sorted(set(policy_successes_by_seed) - set(null_by_seed))}, "
            f"null-only {sorted(set(null_by_seed) - set(policy_successes_by_seed))}"
        )
    return tuple(float(policy_successes_by_seed[seed]) - float(null_by_seed[seed]) for seed in sorted(null_by_seed))


def required_paired_nulls(resolution: Mapping[str, Any], *, legacy_null: str = "zero_action") -> tuple[str, ...]:
    """Read the predeclared comparison family; historical gates keep one null."""
    judge = resolution.get("evaluation_spec")
    if judge is None:
        return (legacy_null,)
    required = judge.get("required_paired_nulls") if isinstance(judge, Mapping) else None
    if (
        not isinstance(required, list)
        or not required
        or any(not isinstance(name, str) or name not in ("zero_action", "brace") for name in required)
        or len(set(required)) != len(required)
    ):
        raise GateResolutionError("evaluation_spec must declare unique known required_paired_nulls")
    # The one deliberate species-level rule (decision D-D33): it holds for
    # every embodiment of Compsognathus longipes.
    if judge.get("species") == "compsognathus_longipes" and set(required) != {"zero_action", "brace"}:
        raise GateResolutionError(
            "Compsognathus recovery requires paired comparisons against both zero_action and brace"
        )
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
) -> None:
    """A cached outcome cannot be re-certified after its measured judge moves."""
    judge = resolution.get("evaluation_spec")
    model_id = _resolution_model_id(resolution, stage_dir, expected_model_id)
    if judge is None:
        if model_id != LEGACY_RECOVERY_JUDGE_MODEL_ID:
            raise GateResolutionError(
                "missing recovery evaluation_spec: only an identified historical "
                f"{LEGACY_RECOVERY_JUDGE_MODEL_ID} task may use the legacy judge; every other model and an "
                "unidentified record require a current frozen calibration"
            )
        return
    judge_model_id = _named_model(judge, source="the frozen evaluation_spec") if isinstance(judge, Mapping) else None
    if judge_model_id is None:
        raise GateResolutionError("frozen recovery evaluation_spec has no model identity")
    # Lazy: recovery_calibration imports the resolver's error/threshold types.
    from environments.shared.recovery_calibration import load_recovery_calibration

    calibration = load_recovery_calibration(judge_model_id)
    if judge != calibration.evaluation_spec():
        raise GateResolutionError("frozen recovery evaluation_spec differs from the current calibration; re-freeze")
    if resolution.get("capability_spec") != calibration.profile["capability_spec"]:
        raise GateResolutionError("frozen recovery capability_spec differs from the current calibration; re-freeze")
    if resolution.get("task_sha256") != calibration.profile["task_sha256"]:
        raise GateResolutionError("frozen recovery task differs from the current calibration; re-freeze")


def evaluate_recovery_gate_from_resolution(
    stage_dir: "str | Path",
    *,
    current_task_sha256: str,
    policy_successes_by_seed: Mapping[int, bool],
    null_controller_id: str = "zero_action",
    expected_model_id: ModelId | None = None,
    expected_resolution_sha256: str | None = None,
):
    """The full W5 path: load the frozen resolution, pair, judge.

    This is the only supported way to produce an advancing recover-gate
    verdict: thresholds come from the frozen capability spec, the paired
    differences come from the frozen null manifest, and both absence and
    staleness have already blocked upstream.
    """
    resolution = require_gate_resolution(stage_dir, current_task_sha256=current_task_sha256)
    if expected_resolution_sha256 is not None and resolution["resolution_sha256"] != expected_resolution_sha256:
        raise GateResolutionError("the frozen resolution changed while checking the recovery evidence")
    validate_current_recovery_judge(resolution, stage_dir=stage_dir, expected_model_id=expected_model_id)
    thresholds = thresholds_from_resolution(resolution)
    required = required_paired_nulls(resolution, legacy_null=null_controller_id)
    if resolution.get("evaluation_spec") is not None and thresholds.min_paired_success_delta_lcb is None:
        raise GateResolutionError("the calibrated recovery comparison family requires a paired success threshold")
    outcomes = tuple(outcome for _seed, outcome in sorted(policy_successes_by_seed.items()))
    results: list[tuple[str, RecoveryGateResult]] = []
    for controller_id in required:
        paired = None
        if thresholds.min_paired_success_delta_lcb is not None:
            paired = paired_differences_from_resolution(
                resolution, policy_successes_by_seed, null_controller_id=controller_id
            )
        results.append(
            (controller_id, evaluate_recovery_gate(RecoveryPanel(outcomes, paired_null_differences=paired), thresholds))
        )
    return _combined_null_results(results)


def evaluate_recovery_selection(
    resolution: Mapping[str, Any],
    policy_successes_by_seed: Mapping[int, bool],
    null_successes_by_controller: Mapping[str, Mapping[int, bool]],
    *,
    null_controller_id: str = "zero_action",
):
    """The frozen gate's verdict on a SELECTION panel: the handoff choice's ranking input (decision D-D80).

    The same thresholds, comparison family and combination as
    :func:`evaluate_recovery_gate_from_resolution`, but paired against the
    required nulls rolled on the selection seeds
    (*null_successes_by_controller*, each over exactly the policy panel's
    seeds) rather than the frozen null manifest, which pairs only the
    certification seeds.  It ranks candidates and certifies nothing: the
    chosen pair is then judged on the frozen panel through the resolver's
    own entry point.  Raises :class:`GateResolutionError` on a missing null
    or a seed set that does not pair.
    """
    thresholds = thresholds_from_resolution(resolution)
    required = required_paired_nulls(resolution, legacy_null=null_controller_id)
    if resolution.get("evaluation_spec") is not None and thresholds.min_paired_success_delta_lcb is None:
        raise GateResolutionError("the calibrated recovery comparison family requires a paired success threshold")
    outcomes = tuple(outcome for _seed, outcome in sorted(policy_successes_by_seed.items()))
    results: list[tuple[str, RecoveryGateResult]] = []
    for controller_id in required:
        paired = None
        if thresholds.min_paired_success_delta_lcb is not None:
            null_by_seed = null_successes_by_controller.get(controller_id)
            if null_by_seed is None:
                raise GateResolutionError(
                    f"required paired null {controller_id!r} was not rolled on the selection panel "
                    f"({sorted(null_successes_by_controller)})"
                )
            if set(null_by_seed) != set(policy_successes_by_seed):
                raise GateResolutionError(
                    f"selection panel seeds of null {controller_id!r} do not pair with the policy panel's"
                )
            paired = tuple(
                float(policy_successes_by_seed[seed]) - float(null_by_seed[seed]) for seed in sorted(null_by_seed)
            )
        results.append(
            (controller_id, evaluate_recovery_gate(RecoveryPanel(outcomes, paired_null_differences=paired), thresholds))
        )
    return _combined_null_results(results)


def _combined_null_results(results: "list[tuple[str, RecoveryGateResult]]") -> RecoveryGateResult:
    """One verdict over the comparison family: every null's result must pass, and the paired bound is the minimum."""
    if len(results) == 1:
        return results[0][1]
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
