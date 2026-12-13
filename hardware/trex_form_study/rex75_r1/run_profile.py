"""Reproduce the three R1 profile batches in a fresh output directory, then check linkage and loads."""

import argparse
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("destination", type=Path)
    args = p.parse_args()
    dest = args.destination.resolve()
    dest.mkdir(parents=True, exist_ok=False)
    poses = dest / "poses"

    def run(script, *args):
        subprocess.run([sys.executable, HERE / script, *args], check=True)

    for label, gait, lift, settings, delays, seeds in [
        ("profile", "nominal", "10", ["N", "X4high"], ["4"], ["3042", "3043"]),
        ("profile_brisk", "brisk", "6", ["N", "X4high"], ["4"], ["3042", "3043"]),
        ("profile_delay", "nominal", "10", ["N"], ["0", "6", "8"], ["3044"]),
    ]:
        run(
            "walk.py",
            "--models",
            "refined",
            "--gaits",
            gait,
            "--lift-mm",
            lift,
            "--tail-scale",
            "0.65",
            "--settings",
            *settings,
            "--delays",
            *delays,
            "--seeds",
            *seeds,
            "--out",
            dest / (label + ".csv"),
            "--poses",
            poses,
        )
    files = sorted(poses.glob("refined_*.npz"))
    assert len(files) == 22
    run("ankle.py", *files, "--output", dest / "profile_ankle.json")
    run("loads.py", *files, "--output", dest / "profile_ankle_loads.csv")
    run("checks.py", *files, "--output", dest / "profile_checks.json")


if __name__ == "__main__":
    main()
