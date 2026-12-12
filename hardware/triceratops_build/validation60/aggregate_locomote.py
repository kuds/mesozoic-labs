"""Combine the eight build pilot evaluations using only the Python standard library.

Run `python aggregate_locomote.py DIR` on the directory containing locomote-*
runs. The two baseline panels use zero PPO correction. Cruise metrics weight
each moving episode equally except tracking, which pools eligible time steps.
Peak, clip and limit counts cover all 25 requests. A torque cap means the
actual randomized force limit was reached, independently of 95% saturation.
"""

import argparse
import csv
import hashlib
import json
import math
import zipfile
from itertools import product
from pathlib import Path
from statistics import fmean

HERE = Path(__file__).resolve().parent
PANEL = list(product((0.1125, 0.075, 0.15, 0.1125), (0, 0.13, -0.13, 0.26, -0.26))) + [(0, 0)] * 5
EXPECTED = [(seed, v, yaw) for seed, (v, yaw) in enumerate(PANEL, 1201)]
PAIR = ("policy.zip", "vecnormalize.pkl")


def read_panel(path):
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    if [(int(r["seed"]), float(r["speed"]), float(r["offset"])) for r in rows] != EXPECTED:
        raise ValueError(f"Missing or mismatched panel cases in {path}")
    for r in rows:
        if r["complete"] != "True" or float(r["seconds"]) != 20 or r["fell"] != "False":
            raise ValueError(f"Cannot compare incomplete trial {r['seed']} in {path}")
        if not all(
            math.isfinite(float(v))
            for k, v in r.items()
            if v and k not in {"complete", "fell", "termination", "target_clipped", "four_beat"}
        ):
            raise ValueError(f"Nonfinite trial data in {path}")
    return rows


def training(folder, arm, seed):
    if not seed:
        return dict(steps=0)
    rec = json.loads((folder / "run_record.json").read_text())
    if (rec["stage"], rec["seed"], rec["guided"], rec.get("refined", False), rec["steps"]) != (
        "locomote",
        seed,
        arm != "direct",
        arm == "refined",
        40960,
    ):
        raise ValueError(f"Wrong training run in {folder}")
    for name in PAIR:
        if hashlib.sha256((folder / name).read_bytes()).hexdigest() != rec["sha256"][name]:
            raise ValueError(f"Checkpoint mismatch in {folder / name}")
    return dict(
        steps=rec["steps"],
        source_hold=rec["hold"]["source_run"],
        train_episodes=len(rec["endings"]),
        train_completed=rec["endings"].count("complete"),
        train_requests=len(rec["requests"]),
        train_stops=sum(v == 0 for v, _ in rec["requests"]),
        policy_sha256=rec["sha256"]["policy.zip"],
        vecnormalize_sha256=rec["sha256"]["vecnormalize.pkl"],
    )


def metrics(rows):
    walk = [r for r in rows if float(r["speed"])]
    stand = [r for r in rows if not float(r["speed"])]

    def tracking(part):
        return sum(int(r["tracking_hits"]) for r in part) / sum(int(r["tracking_steps"]) for r in part)

    order = [float(r["order_fraction"]) for r in walk if r["order_fraction"]]
    return dict(
        walks=len(walk),
        speed_mae_mps=fmean(abs(float(r["cruise_mps"]) - float(r["speed"])) for r in walk),
        walk_tracking=tracking(walk),
        max_heading_error_deg=max(float(r["heading_error_deg"]) for r in walk),
        four_beat=sum(r["four_beat"] == "True" for r in walk),
        mean_order_fraction=fmean(order) if order else None,
        mean_touchdowns=fmean(int(r["touchdowns"]) for r in walk),
        mean_clear_swings=fmean(int(r["clear_swings"]) for r in walk),
        with_flight=sum(float(r["flight_fraction"]) > 0 for r in rows),
        torque_caps=sum(float(r["peak_drive_ratio"]) >= 1 for r in rows),
        target_clips=sum(r["target_clipped"] == "True" for r in rows),
        **{
            f"max_{field}": max(float(r[field]) for r in rows)
            for field in (
                "peak_drive_ratio",
                "saturation_fraction",
                "target_clip_fraction",
                "leg_rms_ratio",
                "x4_rpm",
                "x6_rpm",
            )
        },
        stands=len(stand),
        stand_tracking=tracking(stand),
        stand_min_foot_N=min(float(r["min_foot_N"]) for r in stand),
        stand_touchdowns=sum(int(r["touchdowns"]) for r in stand),
    )


def aggregate(root, out, archive=None):
    trials, summaries = [], []
    files = {"aggregate_locomote.py": Path(__file__)}
    for arm in ("direct", "guided", "refined"):
        for seed in (171, 271) if arm == "direct" else (None, 171, 271):
            folder = root / f"locomote-{arm}-{seed or 'baseline'}"
            panel = folder / "eval.csv"
            if not seed and not panel.exists():
                panel = folder.with_suffix(".csv")
            rows = read_panel(panel)
            meta = dict(arm=arm if seed else f"{arm}-baseline", train_seed=seed)
            record = training(folder, arm, seed)
            trials.extend(dict(**meta, steps=record["steps"], **row) for row in rows)
            summaries.append(dict(**meta, **record, **metrics(rows)))
            files[f"{folder.name}/eval.csv"] = panel
            if seed:
                for key in (*PAIR, "run_record.json", "settings.json"):
                    files[f"{folder.name}/{key}"] = folder / key

    out.mkdir(parents=True, exist_ok=True)
    for filename, data in (("locomote.csv", trials), ("locomote_training.csv", summaries)):
        with (out / filename).open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(data[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(data)
        files[f"results/{filename}"] = out / filename
    if archive:
        with zipfile.ZipFile(archive, "w") as z:
            for name, file in files.items():
                z.writestr(zipfile.ZipInfo(name), file.read_bytes(), compress_type=zipfile.ZIP_DEFLATED)
        with zipfile.ZipFile(archive) as z:
            if z.testzip() is not None:
                raise ValueError(f"Failed archive integrity check for {archive}")
    for row in summaries:
        print(
            "{arm} {seed} | MAE {speed_mae_mps:.5f} m/s, tracked {walk_tracking:.2%}, "
            "four-beat {four_beat}/{walks}, flight {with_flight}, caps {torque_caps}, clips {target_clips}, "
            "peak {max_peak_drive_ratio:.3f}, RMS {max_leg_rms_ratio:.3f}, "
            "X4/X6 {max_x4_rpm:.1f}/{max_x6_rpm:.1f} rpm, stand {stand_tracking:.2%}, "
            "min foot {stand_min_foot_N:.2f} N".format(seed=row["train_seed"] or "", **row)
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--out", type=Path, default=HERE / "results")
    parser.add_argument("--zip", type=Path)
    args = parser.parse_args()
    aggregate(args.root, args.out, args.zip)
