"""Run the initial stationary PPO comparisons with identical starts, schedules and checks."""

import argparse
import csv
import hashlib
import json
import os
import statistics
import subprocess
import sys
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
ARMS = ("original", "support", "shaped", "home", "gain", "both")
SEEDS = (71, 72)
STEPS = 32768


def settings(arm, *, stress=False):
    """Vary the objective only. The model, command, observation and action scales stay fixed."""
    if arm not in ARMS:
        raise ValueError(arm)
    cfg = json.loads((HERE / "neutral_hold.json").read_text())
    if stress:
        # Simulation-only exposure test. Evaluation always uses the original 0, 10 and 20 N panel.
        cfg.update(push_prob=1.0, push_dv_max_mps=0.26)
    if arm in ("original", "support"):
        cfg = {
            k: v for k, v in cfg.items() if not k.startswith("w_hold_") or (arm == "support" and k == "w_hold_support")
        }
    return cfg, 80 if arm in ("home", "both") else 0, 8 if arm in ("gain", "both") else 0


def run(out, arm, seed, stress):
    name = f"{arm}-{seed}" if arm else "zero"
    folder = out / name
    folder.mkdir()
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MUJOCO_GL="disable")
    with (folder / "run.log").open("w") as log:

        def execute(*args):
            subprocess.run(
                [sys.executable, *map(str, args)], cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, check=True
            )

        source = []
        if arm:
            config, home, gain = settings(arm, stress=stress)
            path = folder / "config.json"
            path.write_text(json.dumps(config, indent=2) + "\n")
            execute(
                HERE.parent / "rl" / "train.py",
                "--model",
                "trike60_C_closed_capsule_fore128",
                "--env-config",
                path,
                "--out",
                folder,
                "--seed",
                seed,
                "--total-steps",
                STEPS,
                "--n-envs",
                2,
                "--vec",
                "dummy",
                "--n-steps",
                512,
                "--batch-size",
                256,
                "--net",
                "128,128",
                "--lr-start",
                0.0001,
                "--log-std-init",
                -2.5,
                "--checkpoint-every",
                8192,
                "--log-every",
                4096,
                "--eval-every",
                0,
                "--eval-commands",
                0,
                "--terrain-ramp-from",
                8192,
                "--terrain-ramp-to",
                24576,
                "--home-pull-coef",
                home,
                "--gain-penalty-coef",
                gain,
            )
            source = ["--run-dir", folder]
        execute("-m", "hardware.triceratops_build.validation60.hold_eval", *source, "--out", folder / "eval.csv")
    print(f"Evaluated {name}", flush=True)


def evaluated_rows(out, arm, seed):
    from .hold_eval import FORCES, SECONDS
    from .hold_eval import SEEDS as EVAL_SEEDS

    name = f"{arm}-{seed}" if arm else "zero"
    with (out / name / "eval.csv").open() as stream:
        rows = [dict(arm=arm or "zero", train_seed=seed, **r) for r in csv.DictReader(stream)]
    panel = [(int(row["seed"]), int(row["push_N"])) for row in rows]
    if panel != [(start, force) for force in FORCES for start in EVAL_SEEDS]:
        raise RuntimeError(f"Incomplete evaluation panel for {name}")
    if any(int(r["steps"]) != (STEPS if arm else 0) or float(r["seconds"]) > SECONDS for r in rows):
        raise RuntimeError(f"Missing or stale evaluation for {name}")
    return rows


def diagnostics(folder):
    """One auditable row per completed optimizer run, without committing binary checkpoints."""
    record = json.loads((folder / "run_record.json").read_text())
    settings = record["settings"]
    session = record["sessions"][-1]
    history = [json.loads(line) for line in (folder / "train_health.jsonl").read_text().splitlines()]
    if session["status"] != "completed" or [r["timesteps"] for r in history] != list(range(1024, STEPS + 1, 1024)):
        raise ValueError(f"Incomplete optimizer run in {folder}")
    with zipfile.ZipFile(folder / "checkpoints" / f"trike60_{STEPS}_steps.zip") as archive:
        digest = hashlib.sha256(archive.read("policy.pth")).hexdigest()
    return dict(
        arm=folder.name.rsplit("-", 1)[0],
        train_seed=settings["seed"],
        steps=history[-1]["timesteps"],
        episodes=sum(r["episodes"] for r in history),
        time_limits=sum(r["endings"].get("time_limit", 0) for r in history),
        home_coef=settings.get("home_pull_coef", 0),
        gain_coef=settings.get("gain_penalty_coef", 0),
        push_prob=settings["env_config"]["push_prob"],
        push_dv_max_mps=settings["env_config"]["push_dv_max_mps"],
        support_rollouts=sum(r["rewards"]["r_hold_support"] < 0 for r in history),
        **{
            key: statistics.mean(r["rewards"][key] for r in history)
            for key in history[0]["rewards"]
            if key.startswith("r_hold_")
        },
        policy_sha256=digest,
    )


def write_table(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(k for r in rows for k in r)), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def summarize(out, arms=ARMS, seeds=SEEDS):
    cases = [(arm, seed) for seed in seeds for arm in arms]
    rows = [row for arm, seed in [(None, None), *cases] for row in evaluated_rows(out, arm, seed)]
    logs = [diagnostics(out / f"{arm}-{seed}") for arm, seed in cases]
    write_table(out / "hold_training.csv", rows)
    write_table(out / "hold_optimizer.csv", logs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path, help="Fresh output directory")
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS)
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    parser.add_argument("--stress", action="store_true", help="Increase only the training push distribution")
    args = parser.parse_args()
    if len(set(args.arms)) != len(args.arms) or len(set(args.seeds)) != len(args.seeds) or args.jobs < 1:
        parser.error("Use unique arms and seeds and at least one worker")
    out = args.out.resolve()
    out.mkdir(parents=True)
    tasks = [(None, None), *((arm, seed) for seed in args.seeds for arm in args.arms)]
    with ThreadPoolExecutor(max_workers=args.jobs) as workers:
        runs = [workers.submit(run, out, arm, seed, args.stress) for arm, seed in tasks]
        for job in runs:
            job.result()
    summarize(out, args.arms, args.seeds)


if __name__ == "__main__":
    main()
