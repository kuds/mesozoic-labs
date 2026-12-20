"""Bridge native swimmer checkpoints and reports to Batch storage."""

import re
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

from environments.shared.file_io import atomic_write_json, read_json_object, sha256_hex
from environments.shared.model_id import ModelId
from notebook_support.sb3 import saved_reports

from . import gcs
from .authorize import FOLDER
from .bucket import Bucket
from .drive import is_owned
from .recipe import MAX_ARCHIVE_BYTES, checkpoint_source

SUMMARY = "reports/summary.json"


def _download(client, targets, source, folder):
    """Read only the explicitly named, published policy from this animal's tree."""
    tree, run, name = source
    path = folder / Path(name).name
    if isinstance(client, Bucket):
        prefix = f"{gcs.ROOT}/logs/{tree}/{run}/"
        for key in (SUMMARY, name):
            matches = [x for x in client.list(prefix + key) if x["name"] == prefix + key]
            if len(matches) != 1:
                raise ValueError("Missing published swimmer checkpoint or summary")
        entry = matches[0]
    else:
        parent = targets[tree]
        parts = (run, *Path(name).parts)
        for index, part in enumerate(parts):
            matches = [x for x in client.list(parent) if x["name"] == part]
            if len(matches) != 1 or not is_owned(matches[0]):
                raise ValueError("Missing, duplicate or foreign swimmer checkpoint")
            entry = matches[0]
            if (index < len(parts) - 1) != (entry["mimeType"] == FOLDER):
                raise ValueError("Invalid checkpoint path")
            parent = entry["id"]
    if not 0 < int(entry["size"]) <= MAX_ARCHIVE_BYTES:
        raise ValueError("Invalid policy archive size")
    if isinstance(client, Bucket):
        client.download(entry, path)
    else:
        client.download(entry["id"], path)
        if sha256_hex(path) != entry.get("sha256Checksum"):
            raise ValueError("Corrupt swimmer checkpoint")
    return path


def periodic(storage, stage, row, saved):
    """A poll can see a rollout later than the last atomically saved PPO update."""
    latest = row.get("latest_checkpoint")
    print(f"Swimmer {stage} {row['state']} · {row['steps']:,} / {row['target']:,} decisions", flush=True)
    if not latest or latest == f"{stage}.zip":
        return saved  # Final policies are sealed with their screen and reports below.
    match = re.fullmatch(rf"checkpoints/{stage}-([0-9]+)\.zip", latest)
    if not match:
        raise ValueError("Unexpected swimmer checkpoint")
    # The trainer's counters include any warm start. Recovery counts only work done by this job.
    budget = storage.identity["budget"]
    consumed = budget - (row["target"] - int(match[1]))
    if not 0 < consumed < budget:
        raise ValueError("Checkpoint outside the requested swimmer budget")
    if consumed > saved:
        storage.snapshot(consumed, checkpoint=latest)
    return max(saved, consumed)


def _verify(run, config, budget):
    saved_reports.validate_report(run, ModelId(config.species, "anatomical"), config.behavior)
    screen = read_json_object(run / "screen.json") or {}
    if (
        not read_json_object(run / SUMMARY)
        or screen.get("seeds") != [int(seed) for seed in config.eval_seeds.split()]
        or screen.get("record_forces") is not config.record_forces
        or not screen.get("checkpoint_sha256")
    ):
        raise ValueError("Incomplete or mismatched swimmer screen")
    trained = 0
    if budget:
        progress = read_json_object(run / "progress.json") or {}
        if (
            progress.get("state") != "complete"
            or progress["total_decisions"] != screen["total_decisions"]
            or progress["total_decisions"] < progress["target_decisions"]
            or sha256_hex(run / f"{config.behavior}.zip") != screen["checkpoint_sha256"]
        ):
            raise ValueError("Incomplete swimmer training or mismatched final policy")
        # PPO finishes the last rollout. Exclude steps already present in an external policy.
        trained = budget + progress["total_decisions"] - progress["target_decisions"]
    print(f"Experimental swimmer screen complete · {screen['total_decisions']:,} total decisions", flush=True)
    return trained


def run_screen(session_type, storage, targets, config, saved, sealed, resume):
    run = storage.run
    budget = storage.identity["budget"]
    if not sealed:
        run.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=run.parent) as temp:
            settings = config
            if resume:
                if not 0 < saved < budget:
                    raise ValueError("No remaining swimmer training budget")
                # Native continuation always creates a fresh segment. Keep its source outside the output.
                previous = run.rename(Path(temp) / "previous")
                (policy,) = (previous / "checkpoints").glob(f"{config.behavior}-*.zip")
                settings = replace(config, checkpoint_path=str(policy), total_timesteps=budget - saved)
            elif config.checkpoint_path:
                policy = _download(storage.client, targets, checkpoint_source(config), Path(temp))
                settings = replace(config, checkpoint_path=str(policy))
            session = session_type(storage, settings, saved)
            session.run()
            session.report()
        atomic_write_json(run / "batch.json", {**storage.identity, "resumed_after": saved})
    trained = _verify(run, config, budget)
    if not sealed:
        storage.snapshot(trained, final=True)
    storage.publish()
