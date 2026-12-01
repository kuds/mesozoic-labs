"""Compare stance panel rows field by field: the diagnostic sheet's checks V1, V2 and V4
(runs/trike60-main-stance-diag_STEPS.md, section 5). Read-only: the files are read as data; nothing in them is run.

  python -I -B stance_probe_compare.py csv RUN.csv LOCAL.csv
      Two certificates' stance_heading_panel_selected.csv, every heading (V1: the run's own file from Drive against
      the one re-rolled here; V4: the local certificate against the noise-off one). Before any row is compared, the
      stamps every row carries must hold one value in each file and the same value in both (checkpoint,
      normalisation, gate, measurement, protocol, seed start, seed count, horizon, control step); the task digest is
      compared too, except with --other-task (V4, where it must differ). Then each of the 17 per-episode fields of
      every (heading, seed) row, and, if they are not all equal, the V1 "reproduced closely" figures: each heading's
      clean count in both files, and the 0 degree medians of touchdown rate, all-feet support, window displacement
      and settle peak force with their relative difference.
  python -I -B stance_probe_compare.py probe PROBE.json LOCAL.csv
      A stance_floor_probe.py control panel (the unmodified policy) against a certificate's rows at its heading (V2);
      the certificate must have scored the probe's checkpoint and normalisation.

Equal means == on the numbers (NaN equal to NaN). Exit status: 0 all equal; 3 not all equal but "reproduced
closely" (csv mode: every heading's clean count equal and the four medians each within 2 % of the first file's);
1 values differ otherwise (and, with --other-task, 0 when values differ, 1 when none do); 2 the files do not match up
(a stamp differs, rows or fields missing, an empty file).
"""
from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path

# The per-episode fields both forms carry (stance_floor_probe.FIELDS).
FIELDS = (
    "length",
    "all_feet_support",
    "touchdown_rate",
    "window_displacement_m",
    "min_foot_load_share",
    "settle_peak_floor_force_bw",
    "settle_airborne_substeps",
    "episode_yaw_change_deg",
    "max_actuator_saturation_fraction",
    "foot_on_foot_fraction",
    "phantom_support_fraction",
    "nonfoot_load_fraction",
    "flight_fraction",
    "window_airborne_substeps",
    "window_peak_floor_force_bw",
    "settle_touchdowns",
    "max_foot_slide_m",
)
STAMPS = (
    "checkpoint_sha256",
    "normalization_sha256",
    "gate_sha256",
    "measurement_sha256",
    "protocol",
    "seed_start",
    "n_seeds",
    "horizon",
    "control_dt",
)
CLOSE_FIELDS = ("touchdown_rate", "all_feet_support", "window_displacement_m", "settle_peak_floor_force_bw")
CLOSE_TOLERANCE = 0.02


def _number(text: str) -> float:
    return float("nan") if text in ("", "None", "nan") else float(text)


def _read_csv(path: Path) -> tuple[dict[tuple[float, int], dict[str, str]], list[str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)
        header = list(reader.fieldnames or [])
    keyed = {}
    for row in rows:
        if row.get("role") not in (None, "", "policy"):
            continue
        key = (float(row["yaw_deg"]), int(row["panel_seed"]))
        if key in keyed:
            raise SystemExit(f"{path}: two rows for heading {key[0]} seed {key[1]}")
        keyed[key] = row
    return keyed, header


def _equal(a: float, b: float) -> bool:
    return (math.isnan(a) and math.isnan(b)) or a == b


def _median(values: list[float]) -> float:
    finite = sorted(v for v in values if math.isfinite(v))
    if not finite:
        return float("nan")
    mid = len(finite) // 2
    return finite[mid] if len(finite) % 2 else 0.5 * (finite[mid - 1] + finite[mid])


def _stamps(rows: dict, name: str, columns: tuple[str, ...]) -> dict[str, str] | None:
    values = {}
    for column in columns:
        seen = {row.get(column) for row in rows.values()}
        if len(seen) != 1 or None in seen:
            print(f"{name}: stamp {column} holds {sorted(map(str, seen))}, not one value")
            return None
        values[column] = seen.pop()
    return values


def _compare(left: dict, right: dict) -> int:
    """Field by field; returns the number of differing values, or -1 when the rows do not match up."""
    if not left or not right or set(left) != set(right):
        print(f"rows do not match up: {len(left)} left, {len(right)} right, {len(set(left) & set(right))} shared")
        return -1
    differing = 0
    for field in FIELDS:
        equal, worst = 0, 0.0
        for key in left:
            a, b = left[key][field], right[key][field]
            if _equal(a, b):
                equal += 1
            else:
                differing += 1
                worst = max(worst, abs(a - b) if math.isfinite(a) and math.isfinite(b) else math.inf)
        print(f"  {field:<34} {equal:>4}/{len(left)} equal   largest difference {worst:.3g}")
    verdict = "all equal" if differing == 0 else f"{differing} values differ"
    print(f"{len(FIELDS)} fields, {len(left)} rows: {verdict}")
    return differing


def _numbers(rows: dict) -> dict:
    return {key: {field: _number(row[field]) for field in FIELDS} for key, row in rows.items()}


def _closely(left_rows: dict, right_rows: dict) -> bool:
    print("reproduced closely? (each heading's clean count; the 0 degree medians, relative to the first file)")
    ok = True
    for heading in sorted({key[0] for key in left_rows}):
        counts = [
            sum(row["clean"] in ("True", "true", "1") for key, row in rows.items() if key[0] == heading)
            for rows in (left_rows, right_rows)
        ]
        ok &= counts[0] == counts[1]
        print(f"  heading {heading:+g}: clean {counts[0]} / {counts[1]}")
    for field in CLOSE_FIELDS:
        medians = [_median([_number(row[field]) for key, row in rows.items() if key[0] == 0.0]) for rows in (left_rows, right_rows)]
        relative = abs(medians[1] - medians[0]) / abs(medians[0]) if medians[0] else (0.0 if medians[1] == 0 else math.inf)
        within = math.isfinite(relative) and relative <= CLOSE_TOLERANCE
        ok &= within
        print(f"  0 deg median {field:<28} {medians[0]:.6g} / {medians[1]:.6g}  relative {relative:.4f}  {'ok' if within else 'OUTSIDE 2 %'}")
    print(f"reproduced closely: {'yes' if ok else 'no'}")
    return ok


def main() -> int:
    args = [a for a in sys.argv[1:] if a != "--other-task"]
    other_task = "--other-task" in sys.argv[1:]
    if len(args) != 3 or args[0] not in ("csv", "probe") or (other_task and args[0] != "csv"):
        print(__doc__)
        return 2
    mode, left_path, right_path = args[0], Path(args[1]), Path(args[2])
    right_rows, right_header = _read_csv(right_path)
    missing = [field for field in FIELDS if field not in right_header]
    if missing or not right_rows:
        print(f"{right_path.name}: fields missing {missing} or no rows")
        return 2
    print(f"{left_path.name} against {right_path.name}:")
    if mode == "csv":
        left_rows, left_header = _read_csv(left_path)
        missing = [field for field in FIELDS + STAMPS + ("task_sha256", "clean") if field not in left_header or field not in right_header]
        if missing or not left_rows:
            print(f"fields missing {missing} or no rows")
            return 2
        stamps = [_stamps(rows, path.name, STAMPS + ("task_sha256",)) for rows, path in ((left_rows, left_path), (right_rows, right_path))]
        if None in stamps:
            return 2
        for column in STAMPS:
            if stamps[0][column] != stamps[1][column]:
                print(f"stamp {column} differs: {stamps[0][column]} / {stamps[1][column]}")
                return 2
        same_task = stamps[0]["task_sha256"] == stamps[1]["task_sha256"]
        print(f"  stamps: {len(STAMPS)} equal; task {stamps[0]['task_sha256']} / {stamps[1]['task_sha256']}")
        if other_task == same_task:
            print("task digests " + ("equal, but --other-task says they differ" if same_task else "differ"))
            return 2
        differing = _compare(_numbers(left_rows), _numbers(right_rows))
        if differing < 0:
            return 2
        if other_task:
            print("the other task's rows differ from these: the setting took effect" if differing else "no value differs")
            return 0 if differing else 1
        if differing == 0:
            return 0
        return 3 if _closely(left_rows, right_rows) else 1
    probe = json.loads(left_path.read_text(encoding="utf-8"))
    if any(probe["probe"].values()) or probe["zero_action"] or probe.get("scripted_oscillation"):
        print("refusing: the probe JSON is not the unmodified policy")
        return 2
    yaw = float(probe["yaw_deg"])
    right_rows = {key: row for key, row in right_rows.items() if key[0] == yaw}
    if not right_rows:
        print(f"rows do not match up: no rows at heading {yaw:g} in {right_path.name}")
        return 2
    for column, key in (("checkpoint_sha256", "model_sha256"), ("normalization_sha256", "vecnorm_sha256")):
        seen = {row.get(column) for row in right_rows.values()}
        if not probe.get(key) or seen != {probe[key]}:
            print(f"the certificate's {column} is {sorted(map(str, seen))}, the probe's {probe.get(key)}")
            return 2
    left = {(yaw, int(row["panel_seed"])): {field: float(row[field]) for field in FIELDS} for row in probe["rows"]}
    differing = _compare(left, _numbers(right_rows))
    return 2 if differing < 0 else (0 if differing == 0 else 1)


if __name__ == "__main__":
    raise SystemExit(main())
