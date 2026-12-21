"""Compare published Hold diagnostics without loading models or rerunning simulations.

    python -m environments.shared.scripts.compare_hold_endurance RUN_A RUN_B ... [--json]

Each species and swimmer physics timestep stands alone. Measurements use only
matched full trials, taking the median within each training seed before the
median and range across seeds. Unassigned screens contribute no replicates.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from collections.abc import Iterable
from itertools import product
from pathlib import Path
from statistics import median
from typing import Any

from ..action_statistics import OSCILLATION_FIELDS
from ..config import read_recorded_stage_config
from ..curriculum.stance_heading_gate import HEADING_GRID_DEG, STANCE_HEADING_REPORT_JSON
from ..file_io import read_json_object
from ..hold_timing import ENDURANCE_SECONDS, ENDURANCE_SETTLE_SECONDS, HOLD_CONTROL_HZ, SWIM_TIMESTEPS_S
from ..model_id import ModelId
from ..reporting.hold_endurance import ENDURANCE_STEM
from ..run_layout import stage_file
from ..stage_manifest import find_stage_dir
from ..swimmer_config import SPECIES as SWIMMERS
from ..task_fingerprint import TaskFingerprintError, require_checkpoint_task

_FILE = f"{ENDURANCE_STEM}.json"
_ROLES = ("policy", "zero_action")
_DT = 1 / HOLD_CONTROL_HZ
_HORIZON = ENDURANCE_SECONDS * HOLD_CONTROL_HZ
_Row = dict[str, Any]
_Pair = tuple[_Row, _Row]


def _read(root: Path) -> tuple[_Row, int | None, tuple]:
    path = root / "reports" / _FILE
    marine = path.is_file()
    if not marine:
        stage = find_stage_dir(root, "hold")
        path = stage_file(stage, _FILE)
    report = read_json_object(path) or {}
    if report.get("schema") != "hold_endurance/v1" or report.get("diagnostic_only") is not True:
        raise ValueError(f"Missing or invalid Hold diagnostic at {path}")
    species = report["species"]
    if marine:
        config = read_json_object(root / "settings.json") or {}
        digest = report["plant_sha256"]
        seed = report.get("training_seed")
        matches = species in SWIMMERS and report["behavior"] == "hold"
        if config or seed is not None:
            matches = matches and (
                config["plant"]["sha256"] == digest
                and config["species"] == species
                and config["behavior"] == "hold"
                and (seed is None or (config["seed"] == seed and config["requested_decisions"] > 0))
            )
        if summary := read_json_object(root / "reports" / "summary.json"):
            selected = summary.get("selected") or {}
            matches = matches and (
                selected.get("checkpoint_sha256") == report["checkpoint_sha256"]
                and selected.get("plant_sha256") == digest
                and sorted(map(int, selected["seeds"].split())) == sorted(report["reset_seeds"])
            )
        recipe = (
            digest,
            *(config.get(k) for k in ("ppo", "requested_decisions", "initial_decisions", "checkpoint_every")),
        )
    else:
        config = read_recorded_stage_config(stage) or {}
        model = ModelId(species, "anatomical")
        task = require_checkpoint_task(config.get("task_fingerprint"), artifact=str(stage))
        digest = task["task_sha256"]
        run = config["run"]
        seed = run.get("seed")
        recipe = (
            digest,
            config["algorithm"],
            run["hyperparameters_sha256"],
            *(run.get(k) for k in ("n_envs", "timesteps", "eval_freq", "save_freq")),
        )
        provenance = read_json_object(root / "provenance.json") or {}
        matches = (
            species not in SWIMMERS
            and all(model.matches(record) for record in (config, task, report))
            and task["stage"] == 1
            and report["task_sha256"] == digest
            and all(
                config["plant_identity"][key] == task["plant"][key]
                for key in ("physics_sha256", "policy_interface_sha256")
            )
            and provenance.get("training_seed", seed) == seed == report.get("training_seed", seed)
        )
        if heading := read_json_object(stage_file(stage, STANCE_HEADING_REPORT_JSON)):
            matches = matches and heading["task_sha256"] == digest and heading["handoff"] == report["handoff"]
    if not matches or not digest or (seed is not None and (type(seed) is not int or seed < 0)):
        raise ValueError(f"Inconsistent Hold identity in {root}")
    if (report["control_dt"], report["horizon"], report["settle_steps"]) != (
        _DT,
        _HORIZON,
        ENDURANCE_SETTLE_SECONDS * HOLD_CONTROL_HZ,
    ):
        raise ValueError(f"Incompatible Hold timing in {root}")
    return report, seed, recipe


def _full(row: _Row) -> bool:
    return row.get("reached_horizon") is True and row["length"] == _HORIZON and not row.get("physics_failure")


def _metric(full: list[list[_Pair]], key: str) -> _Row:
    by_seed = []
    count = 0
    for pairs in full:
        measured = [
            (a[key], b[key])
            for a, b in pairs
            if all(row.get(key) is not None and math.isfinite(row[key]) for row in (a, b))
        ]
        if measured:
            by_seed.append(tuple(map(median, zip(*measured))))
            count += len(measured)
    result: _Row = {"pairs": count, "seeds": len(by_seed), "unmeasured_full_pairs": sum(map(len, full)) - count}
    for i, role in enumerate(_ROLES):
        values = [pair[i] for pair in by_seed]
        result[role] = {"median": median(values), "min": min(values), "max": max(values)} if values else None
    return result


def compare_hold_endurance(run_dirs: Iterable[Path | str]) -> list[_Row]:
    """Read local run roots. Count missing arms separately from observed early stops."""
    groups: dict[tuple[str, float | None], dict[int, list[_Pair]]] = defaultdict(dict)
    protocols: dict[str, tuple] = {}
    unassigned: Counter[str] = Counter()
    for root in run_dirs:
        report, seed, recipe = _read(Path(root))
        species = report["species"]
        marine = species in SWIMMERS
        grid = SWIM_TIMESTEPS_S if marine else HEADING_GRID_DEG
        resets = sorted(report["reset_seeds"])
        if not resets or len(set(resets)) != len(resets) or any(type(s) is not int or s < 0 for s in resets):
            raise ValueError(f"Invalid reset seeds in {root}")
        rows = {}
        for row in report["episodes"]:
            condition = row["timestep_s" if marine else "yaw_deg"]
            key = (condition, row["seed"], row["role"])
            if (
                condition not in grid
                or row["role"] not in _ROLES
                or key in rows
                or row.get("control_dt") != _DT
                or type(row["seed"]) is not int
                or row["seed"] not in resets
            ):
                raise ValueError(f"Invalid or duplicate trial in {root}")
            rows[key] = row
        protocol = (recipe, report["max_window_displacement_m"], resets)
        if seed is not None and protocols.setdefault(species, protocol) != protocol:
            raise ValueError(f"Incompatible Hold protocol for {species} in {root}")
        unassigned[species] += seed is None
        for timestep in SWIM_TIMESTEPS_S if marine else (None,):
            group = groups[species, timestep]
            if seed is None:
                continue
            if seed in group:
                raise ValueError(f"Duplicate training seed {seed} for {species}")
            group[seed] = [
                (rows.get((c, s, "policy"), {}), rows.get((c, s, "zero_action"), {}))
                for c, s in product((timestep,) if marine else grid, resets)
            ]

    results = []
    for (species, timestep), group in sorted(groups.items()):
        pairs = [pair for trials in group.values() for pair in trials]
        full = [[(a, b) for a, b in trials if _full(a) and _full(b)] for trials in group.values()]
        missing = sum(not a or not b for a, b in pairs)
        completed = sum(map(len, full))
        results.append(
            {
                "diagnostic_only": True,
                "species": species,
                "timestep_s": timestep,
                "reset_seeds": protocols[species][2] if group else [],
                "training_seeds": sorted(group),
                "unassigned": unassigned[species],
                "expected_pairs": len(pairs),
                "missing_pairs": missing,
                "incomplete_pairs": len(pairs) - completed - missing,
                "policy_full": sum(_full(a) for a, _ in pairs),
                "zero_action_full": sum(_full(b) for _, b in pairs),
                "paired_full": completed,
                "window_displacement_m": _metric(full, "window_displacement_m"),
                **{key: _metric(full, key) for key in OSCILLATION_FIELDS},
            }
        )
    return results


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    try:
        results = compare_hold_endurance(args.runs)
    except (ValueError, TypeError, KeyError, TaskFingerprintError) as exc:
        parser.error(f"Cannot compare Hold diagnostics. {exc}")
    if args.json:
        print(json.dumps(results, indent=2, allow_nan=False))
        return
    print("Hold endurance diagnostic · policy / zero action · median [min, max] of training-seed medians")
    for result in results:
        dt = result["timestep_s"]
        protocol = f"{dt * 1000:g} ms water" if dt else "six headings"
        print(
            f"{result['species']} ({protocol}) · seeds {result['training_seeds']} · {result['unassigned']} unassigned"
        )
        print(
            f"  Full trials {result['policy_full']} / {result['zero_action_full']} · "
            f"{result['paired_full']} of {result['expected_pairs']} pairs full · "
            f"{result['incomplete_pairs']} incomplete · {result['missing_pairs']} missing"
        )
        for key, label in (
            ("window_displacement_m", "Drift (m)"),
            ("action_alternating_rms", "Alternating RMS (normalized)"),
            ("action_25hz_rms", "25 Hz RMS (normalized)"),
        ):
            metric = result[key]
            values = [
                f"{v['median']:.4g} [{v['min']:.4g}, {v['max']:.4g}]" if (v := metric[role]) else "n/a"
                for role in _ROLES
            ]
            print(
                f"  {label} {' / '.join(values)} · {metric['pairs']} pairs across {metric['seeds']} seeds"
                f" · {metric['unmeasured_full_pairs']} full pairs unmeasured"
            )


if __name__ == "__main__":
    main()
