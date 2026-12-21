"""Run one anatomical PPO behavior using the existing notebook/CLI workflow."""

import argparse
import json
import logging
import os
import re
from dataclasses import replace
from pathlib import Path

from google.auth.exceptions import GoogleAuthError
from googleapiclient.errors import HttpError

from environments.shared.curriculum.checkpoints import checkpoint_pair_problem, newest_intact_periodic_pair
from environments.shared.paths import REPOSITORY_ROOT, training_logs_root
from environments.shared.result_bundle import (
    read_bundle_status,
    read_gate_verdict,
    read_trunk_record,
    unjudged_stage_dir,
    verify_artifact_manifest,
)
from environments.shared.run_layout import RunLayout, StageLayout
from environments.shared.species_names import require_model_id
from environments.shared.stage_manifest import load_stage_manifest, stage_label, stage_paths
from notebook_support.sb3 import marine_training
from notebook_support.sb3.cli import add_behavior_argument, add_interval_arguments
from notebook_support.sb3.session import Runtime, TrainingConfig, TrainingSession

from . import swimmers
from .authorize import check_folder, connect
from .bucket import Bucket
from .drive import Drive
from .gcs import GCSStorage
from .parents import stage_parents, stage_replicates
from .recipe import checkpoint_source, destination, normalize, screen_config, staged_config, validate_bucket
from .replication import publish_counts
from .reports import verify_reports
from .storage import Storage


class WorkerSession(TrainingSession):
    """Use the synchronous progress observer between environment steps."""

    def __init__(self, storage, config, saved=0):
        super().__init__(REPOSITORY_ROOT, display_inline=False)
        self.runtime = Runtime()
        self.storage = storage
        self.saved = saved
        self.configure(config)
        self.saved_stage = self.config.stage_override

    def open_run(self):
        # Auto selection already staged every certification sibling. Quick
        # tests count other quick tests, never the certification parents.
        if self.species_config is None:
            self.swimmer_output = self.storage.run
        elif self.config.quick_test or self.config.trunk_from != "auto":
            stage_replicates(self.storage.client, self.storage.target, self.storage.run.parent)
        directory = super().open_run()
        if directory != self.storage.run:
            raise RuntimeError("Training and storage run directories differ")
        return directory

    def prepare(self, **kwargs):
        super().prepare(on_progress=self.observe)

    def observe(self, stage, row):
        # Display observers normally disable themselves on exceptions. A failed
        # backup must stop the task instead of quietly training without recovery.
        try:
            self._save(stage, row)
        except Exception as exc:  # noqa: BLE001 - any lost backup must escape the display error handler
            raise SystemExit(f"Cloud checkpoint failed ({type(exc).__name__}). Check the last verified step.") from None

    def _save(self, stage, row):
        if self.swimmer_output is not None:
            self.saved = swimmers.periodic(self.storage, stage, row, self.saved)
            return
        # A quick test can train several nodes, each with its own step counter.
        if stage != self.saved_stage:
            self.saved_stage = stage
            self.saved = 0
            print(f"Training stage: {stage}", flush=True)
        if row.get("latest_checkpoint"):
            policy = Path(row["latest_checkpoint"])
            if checkpoint_pair_problem(policy, policy.with_name(policy.stem + "_vecnorm.pkl")):
                raise ValueError("Invalid final policy pair")
            step = row["steps"]
        else:
            # A spent budget with no final pair is not resumable. Keep the
            # previous snapshot until the trainer publishes the final pair.
            if row["steps"] >= next(node.budget for node in self.plan if node.id == stage):
                return
            if row["steps"] - self.saved < self.config.checkpoint_interval:
                return
            ref = load_stage_manifest(self.model_id).resolve(stage).reference
            path = stage_paths(RunLayout(self.storage.run), self.model_id, ref)[0]
            pair, _ = newest_intact_periodic_pair(StageLayout(path).checkpoints, stage_label(ref))
            if not pair or pair[0] <= self.saved:
                if row["steps"] - self.saved >= self.config.checkpoint_interval * 2:
                    raise RuntimeError("No new intact policy pair")
                return
            step = pair[0]
        self.storage.snapshot(step)
        self.saved = step


def _resume_config(config, run_dir):
    # Automatic selection is done only once. A later job may have published
    # a different candidate since this run's checkpoint was taken.
    recorded = read_trunk_record(run_dir)
    if recorded is None or config.trunk_from not in ("auto", recorded):
        raise ValueError("Missing or mismatched prerequisite run in recovery snapshot")
    _, trunk = normalize(config.species, config.behavior, recorded, kind=config.run_kind)
    model = require_model_id(config.species, config.embodiment)
    chain = load_stage_manifest(model).chain_for(config.behavior)
    interrupted = next((node.id for node in chain if unjudged_stage_dir(run_dir, model_id=model, entry=node)), None)
    return replace(config, trunk_from=trunk, stage_override=interrupted)


def _finished(session, run_dir):
    status = read_bundle_status(run_dir)
    if status == "partial":
        # Quick tests seal an intermediate partial bundle after each passing
        # prerequisite. Publish a partial only if a later gate actually failed.
        layout = RunLayout(run_dir)
        for node in load_stage_manifest(session.model_id).chain_for(session.config.behavior):
            path = stage_paths(layout, session.model_id, node.reference)[0]
            verdict = read_gate_verdict(path)
            if verdict and not verdict["passed"]:
                return status
        return None
    return status


def run(
    client,
    targets,
    *,
    species,
    seed,
    run_id,
    kind,
    image,
    behavior=None,
    trunk_from=None,
    resume=False,
    final_only=False,
    swimmer_options=None,
    checkpoint_every=None,
    eval_freq=None,
):
    if not re.fullmatch(r"[a-z][a-z0-9-]{0,44}[a-z0-9]", run_id):
        raise ValueError("Expected a unique Batch run ID")
    if kind != "screen" and (kind not in ("certify", "quick_test") or swimmer_options is not None):
        raise ValueError("Invalid run kind or swimmer options")
    behavior, trunk_from = normalize(species, behavior, trunk_from, kind=kind)
    tree = destination(species, kind, behavior)
    print(f"Run {run_id} · {tree} · {behavior} · seed {seed} · {image}", flush=True)
    if kind == "screen":
        if checkpoint_every is not None or eval_freq is not None:
            raise ValueError("Pass screen intervals in swimmer options")
        config = screen_config(species, seed, behavior, swimmer_options if swimmer_options is not None else {})
    else:
        config = staged_config(
            species,
            kind,
            checkpoint_every,
            eval_freq,
            behavior=behavior,
            seed=seed,
            run_id=run_id,
            mode="resume" if resume else "train",
            trunk_from=trunk_from,
        )
    run_dir = training_logs_root() / tree / run_id
    if run_dir.exists():
        raise FileExistsError("Worker requires a fresh local run directory")
    identity = dict(
        image=image,
        tree=tree,
        seed=seed,
        interval=config.checkpoint_interval,
        run_id=run_id,
        behavior=behavior,
        trunk_from=trunk_from,
    )
    if config.eval_freq is not None:
        identity["eval_freq"] = config.eval_freq
    if kind == "screen":
        identity.update(budget=marine_training.timestep_budget(config), options=swimmer_options or {})
    if isinstance(client, Bucket):
        marker = {"marker": swimmers.SUMMARY} if kind == "screen" else {}
        storage = GCSStorage(client, run_dir, identity, final_only=final_only, **marker)
    else:
        if final_only:
            raise ValueError("--final-only requires Cloud Storage")
        storage = Storage(client, targets["recovery"], targets[tree], run_dir, identity)
    storage.open(resume)
    saved, sealed = storage.restore() if resume else (0, False)

    if kind == "screen":
        return swimmers.run_screen(WorkerSession, storage, targets, config, saved, sealed, resume)

    def publish(status, step):
        verify_artifact_manifest(run_dir)
        if status == "complete":
            verify_reports(run_dir, config, sealed=sealed)
        print(f"Training outcome: {status}", flush=True)
        if not sealed:
            # Only freeze a publication that has passed its checks. Otherwise
            # resume can still judge the last saved policy pair and retry reporting.
            storage.snapshot(step, final=True)
        storage.publish()
        if kind == "certify":
            try:
                publish_counts(storage, species)
            except Exception as exc:
                print(
                    f"Run published. Replication refresh failed ({type(exc).__name__}). Recount separately.", flush=True
                )
                if status == "complete":
                    raise

    if sealed:
        status = read_bundle_status(run_dir)
        publish(status, saved)
    else:
        if resume:
            config = _resume_config(config, run_dir)
            print(f"Restored {run_id} at {saved:,} steps ({config.stage_override or behavior})", flush=True)
        if config.trunk_from:
            tree = destination(species, "certify")
            stage_parents(client, targets[tree] if targets else tree, training_logs_root() / tree, config.trunk_from)
        session = WorkerSession(storage, config, saved)
        try:
            session.run()
            session.report()
        finally:
            # Only a failed gate may publish on an exceptional exit. A complete
            # manifest can predate both the report and a reporting exception.
            status = _finished(session, run_dir)
            if status in ("partial", "failed"):
                publish(status, session.saved)
        if status == "complete":
            publish(status, session.saved)
    if status != "complete":
        raise RuntimeError("Run did not certify")


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for flag in ("species", "run-id", "image"):
        parser.add_argument("--" + flag, required=True)
    parser.add_argument("--kind", default="certify", choices=("certify", "quick_test", "screen"))
    add_interval_arguments(parser)
    parser.add_argument("--swimmer-options", type=json.loads)
    add_behavior_argument(parser)
    parser.add_argument("--trunk-from")
    parser.add_argument("--seed", type=int, default=TrainingConfig.seed)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--final-only", action="store_true")
    args = parser.parse_args()
    logging.getLogger("googleapiclient.http").setLevel(logging.ERROR)
    # Drop the secret from the environment before any training subprocesses run.
    secret = os.environ.pop("MESO_DRIVE", None)
    bucket = os.environ.pop("GCS_BUCKET", None)
    if (secret is None) == (bucket is None):
        parser.error("Set exactly one of GCS_BUCKET or MESO_DRIVE")
    try:
        if bucket is not None:
            validate_bucket(bucket)
            run(Bucket.connect(bucket), None, **vars(args))
            return
        config = json.loads(secret)
        files = connect(config)
        targets = config["targets"]
        args.behavior, args.trunk_from = normalize(args.species, args.behavior, args.trunk_from, kind=args.kind)
        labels = {"recovery", destination(args.species, args.kind, args.behavior)}
        if args.kind == "screen":
            screen = screen_config(args.species, args.seed, args.behavior, args.swimmer_options or {})
            if screen.checkpoint_path:
                labels.add(checkpoint_source(screen)[0])
        if args.trunk_from:
            labels.add(destination(args.species, "certify"))
        for label in labels:
            check_folder(files, targets[label], label)
        run(Drive(files, config.get("colab_runs")), targets, **vars(args))
    except (GoogleAuthError, HttpError) as exc:
        raise SystemExit(f"Storage request failed ({type(exc).__name__}). Check authorization and quota.") from None


if __name__ == "__main__":
    main()
