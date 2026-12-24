"""Train several seeds of one land recipe side by side on a single Batch VM.

Each seed is an ordinary worker process with its own run ID, logs tree, recovery
points and gate. One seed's failure never stops the others.
"""

import argparse
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread

from environments.shared.file_io import read_json_object
from environments.shared.paths import training_logs_root

from . import gcs
from .bucket import Bucket
from .recipe import destination, pack_runs, validate_bucket


def _published(client, tree, run_id):
    """The archived training outcome, or None while the run is unfinished."""
    key = f"{gcs.ROOT}/logs/{tree}/{run_id}/{gcs.MANIFEST}"
    for entry in client.list(key):
        if entry["name"] == key:
            with TemporaryDirectory() as tmp:
                path = Path(tmp) / "manifest.json"
                client.download(entry, path)
                return (read_json_object(path) or {}).get("status", "unreadable")
    return None


def _has_progress(client, tree, run_id):
    return any(client.list(f"{gcs.ROOT}/{area}/{tree}/{run_id}/") for area in ("recovery", "logs"))


def _start(seed, run_id, args):
    """Replicas must not share a logs tree. Each stages its own parents and siblings there."""
    process = subprocess.Popen(
        [sys.executable, "-m", "deploy.batch.worker", *args, "--seed", str(seed), "--run-id", run_id],
        env={**os.environ, "MESOZOIC_LOGS_ROOT": str(training_logs_root() / run_id)},
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        errors="replace",
    )

    def relay():
        for line in process.stdout:
            sys.stdout.write(f"[seed {seed}] {line}")
            sys.stdout.flush()

    thread = Thread(target=relay, daemon=True)
    thread.start()
    return process, thread


def run(connect, runs, tree, args, *, resume=False):
    """Wait for every seed, then return whether all of them passed and finished cleanly."""
    workers = {}
    client = connect() if resume else None
    for seed, run_id in runs.items():
        flags = []
        if resume:
            if status := _published(client, tree, run_id):
                print(f"Seed {seed} already finished ({status}). Not training it again.", flush=True)
                continue
            if _has_progress(client, tree, run_id):
                flags = ["--resume"]
            else:
                # A VM can stop before the first save. With nothing stored the run ID is still free.
                print(f"Seed {seed} has no saved progress. Starting it over.", flush=True)
        workers[seed] = _start(seed, run_id, [*args, *flags])
    codes = {}
    for seed, (process, thread) in workers.items():
        codes[seed] = process.wait()
        thread.join(timeout=30)

    client = connect()
    passed = 0
    for seed, run_id in runs.items():
        status = _published(client, tree, run_id)
        code = codes.get(seed, 0)
        if status == "complete":
            passed += 1
            outcome = "passed" if code == 0 else f"passed, then its worker failed (exit code {code}). Check its log."
        elif status is None:
            outcome = f"unfinished (exit code {code}). Check its log, then resume this job."
        else:
            outcome = f"did not pass ({status}). Its evidence is archived."
        print(f"Seed {seed} · {run_id} · {outcome}", flush=True)
    print(f"{passed} of {len(runs)} seeds passed", flush=True)
    return passed == len(runs) and not any(codes.values())


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    for flag in ("species", "kind", "run-id"):
        parser.add_argument("--" + flag, required=True)
    parser.add_argument("--resume", action="store_true")
    # The worker validates every other option.
    args, options = parser.parse_known_args()
    bucket = os.environ.get("GCS_BUCKET", "")
    validate_bucket(bucket)
    if not run(
        lambda: Bucket.connect(bucket),
        pack_runs(args.run_id, args.seeds),
        destination(args.species, args.kind),
        ["--species", args.species, "--kind", args.kind, *options],
        resume=args.resume,
    ):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
