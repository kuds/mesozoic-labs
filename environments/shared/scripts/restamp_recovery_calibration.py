"""Restamp a recovery calibration across an interface-only plant revision.

A calibration can follow an observation layout change when the fixed-command
nulls ignore the observation and the reset stream is unchanged. Verify the
reset golden first. The tool checks the model, physics digest and stage
environment, updates the plant and task hashes, and records the previous
values and reason. Current profiles stay byte-identical. A learned Hold
reference must be measured again after any interface change.

Run ``python -m environments.shared.scripts.restamp_recovery_calibration
--model-id SPECIES EMBODIMENT --reason TEXT``. Omit ``--model-id`` to check
every registered model with a calibration. Supply a new reason for any
revision after Phase C.
"""

from __future__ import annotations

import argparse
import json
import logging
import subprocess
import sys
from pathlib import Path
from typing import Any

from environments.shared.model_id import ModelId
from environments.shared.paths import REPOSITORY_ROOT as _REPOSITORY_ROOT

logger = logging.getLogger(__name__)

RESTAMP_REASON = (
    "BEHAVIOR_RECIPES_PLAN §4.6 Phase C interface bump; fixed-command nulls do not read the observation "
    "and the reset draw stream is unchanged (tests/fixtures/phase_c_reset_golden.json)"
)


class RestampError(RuntimeError):
    """The profile cannot honestly be restamped; it needs a real recalibration."""


def _canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _render(profile: dict[str, Any]) -> str:
    """The committed on-disk form: two-space indent, insertion order, trailing newline."""
    return json.dumps(profile, indent=2, ensure_ascii=False) + "\n"


def current_commit(repository: Path = _REPOSITORY_ROOT) -> str:
    """``git rev-parse HEAD`` of *repository*, or ``"unknown"`` when git cannot answer."""
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=repository,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError) as exc:
        logger.warning(
            "git rev-parse HEAD failed in %s (%s); recording restamped_at_commit = 'unknown'", repository, exc
        )
        return "unknown"


def restamp_recovery_calibration(
    model_id: ModelId,
    *,
    path: str | Path | None = None,
    stage: str = "recover",
    commit: str | None = None,
    reason: str = RESTAMP_REASON,
) -> bool:
    """Restamp *model_id*'s recovery calibration in place; ``True`` when the file changed.

    *path* defaults to ``configs/<species>/<embodiment>/recovery_calibration.json``;
    *reason* is what the appended ``restamp_history`` entry records.
    Raises :class:`RestampError` on every refusal (a profile of another
    model, or one that does not name its model whole, included); never
    writes on one.
    """
    from environments.shared.config import load_stage_config
    from environments.shared.plant_contract import current_plant_identity
    from environments.shared.recovery_calibration import CONFIGS_ROOT, PROFILE_SCHEMA
    from environments.shared.recovery_hold import uses_fixed_command_calibration
    from environments.shared.task_fingerprint import stage_task_fingerprint

    if not isinstance(reason, str) or not reason.strip():
        raise RestampError("the restamp reason must be a non-empty string")
    profile_path = Path(path) if path is not None else model_id.path(CONFIGS_ROOT) / "recovery_calibration.json"
    try:
        original_text = profile_path.read_text(encoding="utf-8")
        profile = json.loads(original_text)
    except (OSError, ValueError) as exc:
        raise RestampError(f"cannot load recovery calibration {profile_path}: {exc}") from exc
    if not isinstance(profile, dict):
        raise RestampError(f"{profile_path} must hold a JSON object")
    if profile.get("schema") != PROFILE_SCHEMA:
        raise RestampError(
            f"{profile_path} has the wrong recovery calibration schema {profile.get('schema')!r}; expected "
            f"{PROFILE_SCHEMA!r}"
        )
    try:
        same_model = model_id.matches(profile)
    except ValueError as exc:
        raise RestampError(f"{profile_path} does not name its model: {exc}") from exc
    if not same_model:
        raise RestampError(f"{profile_path} is not a recovery calibration of {model_id}")

    measured_env = profile.get("recovery_env_kwargs")
    stage_env = load_stage_config(model_id, stage)["env_kwargs"]
    if not isinstance(measured_env, dict) or _canonical(measured_env) != _canonical(stage_env):
        raise RestampError(
            f"{profile_path} recovery_env_kwargs differ from the committed {model_id} {stage!r} [env] block; "
            "a changed task needs a real recalibration, not a restamp"
        )

    recorded_identity = profile.get("plant_identity")
    if not isinstance(recorded_identity, dict):
        raise RestampError(f"{profile_path} records no plant_identity to restamp from")
    current_identity = current_plant_identity(model_id).to_dict()
    if recorded_identity.get("physics_sha256") != current_identity["physics_sha256"]:
        raise RestampError(
            f"{profile_path} was measured on physics {recorded_identity.get('physics_sha256')!r} but the current "
            f"{model_id} plant is {current_identity['physics_sha256']!r}: a physics change moves the quiet reference "
            "and needs a real recalibration, not a restamp"
        )

    fingerprint = stage_task_fingerprint(model_id, stage, env_kwargs=measured_env, plant_identity=current_identity)
    task_sha256 = fingerprint["task_sha256"]

    if recorded_identity == current_identity and profile.get("task_sha256") == task_sha256:
        logger.info("%s already carries the current plant identity and task hash; nothing to restamp", profile_path)
        return False

    if not uses_fixed_command_calibration(model_id):
        raise RestampError(f"{model_id} requires a new certified Hold measurement after a task or interface change")

    history = profile.get("restamp_history")
    if history is None:
        history = []
    if not isinstance(history, list):
        raise RestampError(f"{profile_path} restamp_history must be a list")
    history.append(
        {
            "restamped_at_commit": current_commit() if commit is None else commit,
            "previous_policy_interface_revision": recorded_identity.get("policy_interface_revision"),
            "previous_policy_interface_sha256": recorded_identity.get("policy_interface_sha256"),
            "previous_task_sha256": profile.get("task_sha256"),
            "reason": reason,
        }
    )
    profile["plant_identity"] = current_identity
    profile["task_sha256"] = task_sha256
    profile["restamp_history"] = history

    rendered = _render(profile)
    if rendered == original_text:  # pragma: no cover - identity/hash differed above, so this cannot hold
        return False
    profile_path.write_text(rendered, encoding="utf-8")
    logger.info(
        "Restamped %s: policy interface r%s -> r%s, task %s -> %s",
        profile_path,
        recorded_identity.get("policy_interface_revision"),
        current_identity["policy_interface_revision"],
        history[-1]["previous_task_sha256"],
        task_sha256,
    )
    return True


def main(argv: "list[str] | None" = None) -> int:
    from environments.shared.recovery_calibration import CONFIGS_ROOT
    from environments.shared.species_names import model_ids, require_model_id

    parser = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0])
    parser.add_argument(
        "--model-id",
        nargs=2,
        action="append",
        metavar=("SPECIES", "EMBODIMENT"),
        dest="model_ids",
        help="a model whose recovery calibration to restamp; repeatable (default: every model with a "
        "recovery_calibration.json under the configs root)",
    )
    parser.add_argument(
        "--configs-root",
        type=Path,
        default=None,
        help="read/write <configs-root>/<species>/<embodiment>/recovery_calibration.json instead of the "
        "committed configs/",
    )
    parser.add_argument(
        "--reason",
        default=RESTAMP_REASON,
        help="the restamp_history reason to record (default: the Phase C justification; a later "
        "interface-only revision must name its own)",
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    configs_root = CONFIGS_ROOT if args.configs_root is None else args.configs_root
    targets: list[ModelId] = []
    for species, embodiment in args.model_ids or ():
        try:
            targets.append(require_model_id(species, embodiment))
        except ValueError as exc:
            parser.error(str(exc))
    if not args.model_ids:
        # Built from the manifest's models (review L2): a calibration file no
        # model owns is never picked up by a glob.
        targets = [
            model_id
            for model_id in model_ids()
            if (model_id.path(configs_root) / "recovery_calibration.json").is_file()
        ]
    changed = 0
    for model_id in targets:
        path = model_id.path(configs_root) / "recovery_calibration.json"
        try:
            changed += restamp_recovery_calibration(model_id, path=path, reason=args.reason)
        except RestampError as exc:
            logger.error("Refusing to restamp %s: %s", model_id, exc)
            return 1
    print(f"restamped {changed} of {len(targets)} calibration(s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
