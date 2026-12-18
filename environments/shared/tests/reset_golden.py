"""Capture and update reset traces for the Phase C interface tests.

The v2 fixture records each model and stage under its species and embodiment.
It includes the observation, initial reset, zero-action trajectory and a second
unseeded reset. Comparing both resets catches changes in the random draws
used by training, including draws whose values are discarded.

Use ``--out PATH`` to build a fresh fixture for inspection. To update the
committed fixture, review the differences first. An interface-only change
must preserve both resets and the trajectory. A physics change can also
affect the trajectory. For a deliberate change to reset draws, check that
only the expected fields moved and remeasure any affected recovery profiles.

Recapture only the affected stages. This example updates both T. rex records.

::

    python -m environments.shared.tests.reset_golden \\
        --recapture tyrannosaurus_rex anatomical hold \\
        --recapture tyrannosaurus_rex anatomical recover \\
        --reason "T-Rex physics revision"

The original provenance stays intact. Each recapture records the physics
digest, observation schema, policy interface revision and reason. Its
``source_commit`` identifies the base revision when working on uncommitted
changes. Use ``--source-commit`` to set it explicitly.
"""

from __future__ import annotations

import argparse
import copy
import json
import platform
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from environments.shared.harnesses.reset_record import (
    QUANTIZATION_DECIMALS,
)
from environments.shared.harnesses.reset_record import (
    quantize as _quantize,
)
from environments.shared.harnesses.reset_record import (
    reset_record as _reset_record,
)
from environments.shared.model_id import ModelId

FIXTURE_SCHEMA = "mesozoic.phase-c-reset-golden/v2"
FIXTURE_PATH = Path(__file__).resolve().parent / "fixtures" / "phase_c_reset_golden.json"

#: The capture specification: (model, stage, seeds, steps).  T-Rex hold
#: seeds are the certified run's training seed and the first/second/last
#: publication-panel seeds; the T-Rex recover stage exercises the push schedule;
#: the two Compsognathus recover captures are what a calibration restamp rests on
#: (decision D-C2: a restamp needs the seeded draw stream unchanged).
DEFAULT_SPEC: tuple[tuple[ModelId, str, tuple[int, ...], int], ...] = (
    (ModelId("tyrannosaurus_rex", "anatomical"), "hold", (42, 3042, 3043, 3081), 20),
    (ModelId("tyrannosaurus_rex", "anatomical"), "recover", (3042,), 20),
    (ModelId("compsognathus_longipes", "anatomical"), "recover", (1042, 7042), 20),
    (ModelId("compsognathus_longipes", "robot"), "recover", (1042,), 20),
)


def _nested_set(records: dict[str, Any], model_id: ModelId, stage: str, value: Any) -> None:
    records.setdefault(model_id.species, {}).setdefault(model_id.embodiment, {})[stage] = value


def capture(model_id: ModelId, stage: str, seeds: Sequence[int], steps: int) -> dict[str, Any]:
    """Reset/step traces for one model stage, keyed by seed.

    Builds the stage environment exactly as training does
    (``config.build_env``), then for each seed records the reset state,
    the reset observation, ``steps`` zero-action steps, and the state an
    unseeded follow-up ``reset()`` produces.
    """
    from environments.shared.config import build_env

    env = build_env(model_id, stage)
    try:
        action = np.zeros(env.action_space.shape, dtype=np.float32)
        per_seed: dict[str, Any] = {}
        for seed in seeds:
            observation, _ = env.reset(seed=int(seed))
            reset = _reset_record(env)
            trajectory = []
            for _ in range(int(steps)):
                env.step(action)
                trajectory.append(_quantize(env.data.qpos))
            env.reset()
            per_seed[str(int(seed))] = {
                "reset": reset,
                "observation": _quantize(observation),
                "trajectory": trajectory,
                "second_reset": _reset_record(env),
            }
    finally:
        env.close()
    return {**model_id.record(), "stage": stage, "steps": int(steps), "seeds": per_seed}


def _source_commit() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "--short=7", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def build_fixture(
    spec: Sequence[tuple[ModelId, str, Sequence[int], int]] = DEFAULT_SPEC,
    *,
    source_commit: str | None = None,
) -> dict[str, Any]:
    """The complete fixture document for *spec*."""
    import mujoco

    captures: dict[str, Any] = {}
    for model_id, stage, seeds, steps in spec:
        _nested_set(captures, model_id, stage, capture(model_id, stage, seeds, steps))
    return {
        "schema": FIXTURE_SCHEMA,
        "source_commit": _source_commit() if source_commit is None else source_commit,
        "mujoco_version": mujoco.__version__,
        "numpy_version": np.__version__,
        "platform": platform.platform(),
        "quantization_decimals": QUANTIZATION_DECIMALS,
        "spec": [_spec_entry(model_id, stage, seeds, steps) for model_id, stage, seeds, steps in spec],
        "captures": captures,
    }


def _spec_entry(model_id: ModelId, stage: str, seeds: Sequence[int], steps: int) -> dict[str, Any]:
    return {**model_id.record(), "stage": stage, "seeds": [int(seed) for seed in seeds], "steps": int(steps)}


def recapture_fixture(
    fixture: dict[str, Any],
    keys: Sequence[tuple[ModelId, str]],
    *,
    reason: str,
    source_commit: str | None = None,
) -> dict[str, Any]:
    """*fixture* with the captures named by *keys* (model, stage) re-taken on the current tree.

    Every other capture, and the top-level provenance of the original
    capture, stays byte-identical.  Each re-taken capture is recorded under
    ``recaptures`` with the model's plant identity at re-capture time (its
    physics, and the policy interface and observation schema its observation
    was taken under), so a later physics or interface move is reported as a
    stale recapture rather than as an unexplained mismatch.
    """
    import mujoco

    from environments.shared.plant_contract import current_plant_identity

    if fixture.get("schema") != FIXTURE_SCHEMA:
        raise ValueError(f"recapture needs a {FIXTURE_SCHEMA} fixture, not {fixture.get('schema')!r}")
    spec = {(model_id, stage): (seeds, steps) for model_id, stage, seeds, steps in DEFAULT_SPEC}
    unknown = sorted(f"{model_id} {stage}" for model_id, stage in set(keys) - set(spec))
    if unknown:
        raise ValueError(f"no capture named {unknown}; the spec names {sorted(f'{m} {s}' for m, s in spec)}")
    updated = copy.deepcopy(fixture)
    recaptures = updated.setdefault("recaptures", {})
    for model_id, stage in keys:
        seeds, steps = spec[(model_id, stage)]
        _nested_set(updated["captures"], model_id, stage, capture(model_id, stage, seeds, steps))
        plant = current_plant_identity(model_id)
        _nested_set(
            recaptures,
            model_id,
            stage,
            {
                "reason": reason,
                "source_commit": _source_commit() if source_commit is None else source_commit,
                "physics_revision": int(plant.physics_revision),
                "physics_sha256": plant.physics_sha256,
                "policy_interface_revision": int(plant.policy_interface_revision),
                "observation_schema": _observation_schema(model_id),
                "observation_includes_command_segment": True,
                "mujoco_version": mujoco.__version__,
                "numpy_version": np.__version__,
                "platform": platform.platform(),
            },
        )
    return updated


def _observation_schema(model_id: ModelId) -> str:
    """The observation schema configs/plant_versions.toml declares for *model_id*."""
    from environments.shared.plant_contract.versions import load_plant_versions

    _, versions = load_plant_versions()
    return str(versions[model_id].observation_schema)


_NUMERIC_ARRAY = re.compile(r"\[\s*((?:-?\d[\d.e+-]*,\s*)*-?\d[\d.e+-]*)\s*\]")


def render_fixture(fixture: dict[str, Any]) -> str:
    """Indented JSON with every flat numeric array on one line (reviewable diffs)."""
    rendered = json.dumps(fixture, indent=1, sort_keys=True)
    return _NUMERIC_ARRAY.sub(lambda match: "[" + re.sub(r",\s+", ", ", match.group(1)) + "]", rendered) + "\n"


def load_fixture(path: Path = FIXTURE_PATH) -> dict[str, Any]:
    fixture = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(fixture, dict):
        raise ValueError(f"{path} must hold a JSON object")
    return fixture


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0])
    parser.add_argument("--out", type=Path, default=FIXTURE_PATH, help="where to write the fixture JSON")
    parser.add_argument(
        "--source-commit",
        default=None,
        help="record this commit instead of `git rev-parse --short=7 HEAD` of the working directory",
    )
    parser.add_argument(
        "--recapture",
        nargs=3,
        action="append",
        metavar=("SPECIES", "EMBODIMENT", "STAGE"),
        help="re-take only this capture in the existing --out fixture, leaving every other one untouched; repeatable",
    )
    parser.add_argument("--reason", help="reason to record for the selected recaptures")
    args = parser.parse_args(argv)
    if args.recapture:
        if not args.reason:
            parser.error("--recapture needs --reason")
        try:
            keys = [(ModelId(species, embodiment), stage) for species, embodiment, stage in args.recapture]
        except ValueError as exc:
            parser.error(str(exc))
        fixture = recapture_fixture(load_fixture(args.out), keys, reason=args.reason, source_commit=args.source_commit)
    else:
        fixture = build_fixture(source_commit=args.source_commit)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(render_fixture(fixture), encoding="utf-8")
    print(args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
