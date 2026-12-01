"""Compare stance panel rows field by field: the diagnostic sheet's reproduction checks (runs/trike60-main-stance-diag_STEPS.md, checks V1 and V2).

Two uses, both read-only (the files are read as data; nothing in them is executed):
  1. A certificate's panel CSV against another's (stance_heading_panel_selected.csv, every heading): the run's own
     file from Drive against the one this container re-rolls with stance_gate_report.py.
       python -I -B stance_probe_compare.py csv RUN.csv LOCAL.csv
  2. A stance_floor_probe.py JSON (one heading) against a certificate CSV's rows at that heading.
       python -I -B stance_probe_compare.py probe PROBE.json LOCAL.csv
Rows are matched on (heading, panel seed). Each shared numeric field is compared; the tool prints, per field, how
many rows are bit-equal and the largest absolute difference, then one line "N fields, M rows: all equal" or
"... K values differ". It exits 0 when every compared value is equal, 1 otherwise, 2 when rows do not match up.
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


def _number(text: str) -> float:
    return float("nan") if text in ("", "None", "nan") else float(text)


def _csv_rows(path: Path) -> dict[tuple[float, int], dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    keyed = {}
    for row in rows:
        if row.get("role") not in (None, "", "policy", "selected"):
            continue
        key = (float(row["yaw_deg"]), int(row["panel_seed"]))
        if key in keyed:
            raise SystemExit(f"{path}: two rows for heading {key[0]} seed {key[1]}")
        keyed[key] = row
    return keyed


def _equal(a: float, b: float) -> bool:
    return (math.isnan(a) and math.isnan(b)) or a == b


def _compare(left: dict, right: dict, fields: list[str]) -> int:
    shared = sorted(set(left) & set(right))
    if not shared or set(left) != set(right):
        print(f"rows do not match up: {len(left)} left, {len(right)} right, {len(shared)} shared")
        return 2
    differing = 0
    for field in fields:
        equal, worst = 0, 0.0
        for key in shared:
            a, b = left[key][field], right[key][field]
            if _equal(a, b):
                equal += 1
            else:
                differing += 1
                worst = max(worst, abs(a - b) if math.isfinite(a) and math.isfinite(b) else math.inf)
        print(f"  {field:<34} {equal:>4}/{len(shared)} equal   largest difference {worst:.3g}")
    verdict = "all equal" if differing == 0 else f"{differing} values differ"
    print(f"{len(fields)} fields, {len(shared)} rows: {verdict}")
    return 0 if differing == 0 else 1


def main() -> int:
    if len(sys.argv) != 4 or sys.argv[1] not in ("csv", "probe"):
        print(__doc__)
        return 2
    mode, left_path, right_path = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
    right_rows = _csv_rows(right_path)
    if mode == "csv":
        left_rows = _csv_rows(left_path)
        fields = [field for field in FIELDS if field in next(iter(left_rows.values())) and field in next(iter(right_rows.values()))]
        left = {key: {f: _number(row[f]) for f in fields} for key, row in left_rows.items()}
    else:
        probe = json.loads(left_path.read_text(encoding="utf-8"))
        if any(probe["probe"].values()) or probe["zero_action"] or probe.get("scripted_oscillation"):
            print("refusing: the probe JSON is not the unmodified policy")
            return 2
        yaw = float(probe["yaw_deg"])
        right_rows = {key: row for key, row in right_rows.items() if key[0] == yaw}
        fields = [field for field in FIELDS if field in next(iter(right_rows.values()))]
        left = {(yaw, int(row["panel_seed"])): {f: float(row[f]) for f in fields} for row in probe["rows"]}
    right = {key: {f: _number(row[f]) for f in fields} for key, row in right_rows.items()}
    print(f"{left_path.name} against {right_path.name}:")
    return _compare(left, right, fields)


if __name__ == "__main__":
    raise SystemExit(main())
