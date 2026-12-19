"""Recount certified seeds after publication without rewriting sealed training results."""

import argparse
import json
import os
import shutil
import sys
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory

from environments.shared.config import read_recorded_stage_config
from environments.shared.file_io import sha256_hex
from environments.shared.replication import discover_replicates_for_run
from environments.shared.reporting.run_index import build_model_index
from environments.shared.result_bundle import DEFAULT_PROVENANCE_NAME, load_provenance, read_bundle_status
from environments.shared.result_scope import certification_fields
from environments.shared.run_layout import RunLayout
from environments.shared.seed_plan import stage_seed_conflicts
from environments.shared.species_names import require_model_id, species_ids
from environments.shared.stage_manifest import find_stage_dir, load_stage_manifest

from . import gcs
from .bucket import Bucket
from .parents import stage_replicates
from .recipe import destination, validate_bucket


def _certified_records(root, eligible, model):
    """Filter before seed deduplication. A failed retry must never displace a passing seed."""
    manifest = load_stage_manifest(model)
    for row in build_model_index(root.parent):
        name = row["run_id"]
        source, run = root / name, eligible / name
        provenance = load_provenance(source)
        run.mkdir(parents=True)
        shutil.copyfile(source / DEFAULT_PROVENANCE_NAME, run / DEFAULT_PROVENANCE_NAME)
        stages = {}
        for stage in row["deliverables"]:
            if not stage["certified"]:
                continue
            entry = manifest.by_id(stage["id"])
            path = find_stage_dir(source, entry.reference)
            meta = (read_recorded_stage_config(path) or {}).get("run") or {}
            if "seed" not in meta or stage_seed_conflicts(meta, provenance):
                raise ValueError(f"Inconsistent training seed in {name}/{entry.id}")
            shutil.copytree(path, RunLayout(run).stages_dir / path.name)
            stages[entry.key] = stage
        if read_bundle_status(source) == "complete" and not stages:
            raise ValueError(f"Complete run {name} has no verifiable certified stages")
        yield run, provenance, stages


def recount(client, target, species, *, run_ids=None):
    """Take one fresh listing. Requested cohorts must be present and unambiguous."""
    model = require_model_id(species, "anatomical")
    tree = destination(species, "certify")
    with TemporaryDirectory() as tmp:
        root = Path(tmp) / "records" / tree
        stage_replicates(client, target, root, run_ids=run_ids)
        runs = list(_certified_records(root, Path(tmp) / "eligible" / tree, model))
        if run_ids and set(run_ids) != {run.name for run, _, _ in runs}:
            raise ValueError("Missing, invalid or ambiguous run in the requested group")
        result = {}
        for run, provenance, stages in runs:
            seed = provenance["training_seed"]
            counts = {}
            result[run.name] = {"seed": seed, "certified_stages": counts}
            if not stages:
                continue
            matches = discover_replicates_for_run(run, model_id=model, plant_identity=provenance["plant_identity"])
            for key, stage in stages.items():
                if key not in matches:
                    raise ValueError(f"Missing replication evidence in {run.name}/{stage['id']}")
                peers = [{"run_id": run.name, "training_seed": seed}, *matches[key]]
                replication = {"count": len(peers), "runs": peers}
                scope = certification_fields(
                    source="training",
                    run_kind="certify",
                    panel_passed=stage["panel_passed"],
                    deliverable={**stage, "replication": replication},
                    publishable=True,
                )
                counts[stage["id"]] = {
                    "status": scope["certification_status"],
                    "required": scope["certification_seeds"],
                    **replication,
                }
        return {"species": species, "runs": result}


def _save(client, target, report):
    """Concurrent publications may finish in either order. Never overwrite a larger snapshot."""
    runs = report["runs"]
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "replication.json"
        path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        name = f"replication-{len(runs):06d}-{sha256_hex(path)}.json"
        if isinstance(client, Bucket):
            key = f"{gcs.ROOT}/replication/{target}/{name}"
            if not any(item["name"] == key and client.matches(item, path) for item in client.list(key)):
                client.upload(key, path)
        elif not any(item["name"] == name for item in client.list(target)):
            client.upload(target, name, path)
        print(f"Recounted {len(runs)} runs in {name}", file=sys.stderr, flush=True)


def publish_counts(storage, species):
    report = recount(storage.client, storage.target, species)
    if storage.run.name not in report["runs"]:
        raise ValueError("Published run missing from the replication scan")
    _save(storage.client, storage.target, report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("species", choices=species_ids())
    parser.add_argument("run_ids", nargs="*", help="Restrict the count to these published run IDs")
    parser.add_argument("--save", action="store_true", help="Save the full species recount to Cloud Storage")
    args = parser.parse_args()
    if args.save and args.run_ids:
        parser.error("Only a full species recount can be saved")
    name = os.environ.get("GCS_BUCKET", "")
    validate_bucket(name)
    target = destination(args.species, "certify")
    client = Bucket.connect(name)
    with redirect_stdout(sys.stderr):
        report = recount(client, target, args.species, run_ids=args.run_ids or None)
    if args.save and report["runs"]:
        _save(client, target, report)
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
