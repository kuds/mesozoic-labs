"""Run one anatomical PPO Hold session using the existing notebook/CLI workflow."""

import argparse
import json
import logging
import os
import re
from pathlib import Path

from google.auth.exceptions import GoogleAuthError
from googleapiclient.errors import HttpError

from environments.shared.curriculum.checkpoints import checkpoint_pair_problem, newest_intact_periodic_pair
from environments.shared.paths import REPOSITORY_ROOT, training_logs_root
from environments.shared.result_bundle import read_bundle_status, verify_artifact_manifest
from environments.shared.run_layout import RunLayout, StageLayout
from environments.shared.stage_manifest import load_stage_manifest, stage_label, stage_paths
from notebook_support.sb3.session import Runtime, TrainingConfig, TrainingSession

from .authorize import check_folder, connect, destination
from .drive import Drive
from .storage import Storage


class WorkerSession(TrainingSession):
    """Use the synchronous progress observer between environment steps."""

    def __init__(self, storage, config):
        super().__init__(REPOSITORY_ROOT, display_inline=False)
        self.runtime = Runtime()
        self.storage = storage
        self.saved = 0
        self.configure(config)

    def open_run(self):
        directory = super().open_run()
        if directory != self.storage.run:
            raise RuntimeError("Training and Drive run directories differ")
        return directory

    def prepare(self, **kwargs):
        super().prepare(on_progress=self.observe)

    def observe(self, stage, row):
        # Display observers normally disable themselves on exceptions. A failed
        # backup must stop the task instead of quietly training without recovery.
        try:
            self._save(stage, row)
        except Exception as exc:  # noqa: BLE001 - any lost backup must escape the display error handler
            raise SystemExit(f"Drive checkpoint failed ({type(exc).__name__}). Check the last verified step.") from None

    def _save(self, stage, row):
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


def run(drive, targets, *, species, seed, run_id, kind, image, resume=False):
    if not re.fullmatch(r"[a-z][a-z0-9-]{0,44}[a-z0-9]", run_id):
        raise ValueError("Expected a unique Batch run ID")
    if kind not in ("certify", "quick_test"):
        raise ValueError("Only certification and quick tests are supported")
    tree = destination(species, kind)
    print(f"Run {run_id} · {tree} · seed {seed} · {image}", flush=True)
    config = TrainingConfig(
        species=species,
        embodiment="anatomical",
        seed=seed,
        run_id=run_id,
        run_kind=kind,
        use_google_drive=False,
        auto_disconnect=False,
        mode="resume" if resume else "train",
        checkpoint_every=10_000 if kind == "quick_test" else None,
        trunk_from="",
    )
    run_dir = training_logs_root() / tree / run_id
    if run_dir.exists():
        raise FileExistsError("Worker requires a fresh local run directory")
    identity = dict(image=image, tree=tree, seed=seed, interval=config.checkpoint_interval, run_id=run_id)
    storage = Storage(drive, targets["recovery"], targets[tree], run_dir, identity)
    session = WorkerSession(storage, config)
    storage.open(resume)
    sealed = False
    if resume:
        session.saved, sealed = storage.restore()
        print(f"Restored {run_id} at {session.saved:,} steps", flush=True)
    if not sealed:
        try:
            session.run()
            session.report()
        finally:
            # A failed gate also writes a manifest and exits nonzero. Preserve
            # the evidence without hiding the training failure from Batch.
            if status := read_bundle_status(run_dir):
                verify_artifact_manifest(run_dir)
                print(f"Training outcome: {status}", flush=True)
                storage.snapshot(session.saved, final=True)
                storage.publish()
    else:
        verify_artifact_manifest(run_dir)
        storage.publish()
    if read_bundle_status(run_dir) != "complete":
        raise RuntimeError("Run did not certify")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("species", "run-id", "image"):
        parser.add_argument("--" + flag, required=True)
    parser.add_argument("--kind", default="certify", choices=("certify", "quick_test"))
    parser.add_argument("--seed", type=int, default=TrainingConfig.seed)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    logging.getLogger("googleapiclient.http").setLevel(logging.ERROR)
    # Drop the secret from the environment before any training subprocesses run.
    config = json.loads(os.environ.pop("MESO_DRIVE"))
    try:
        files = connect(config)
        targets = config["targets"]
        for label in ("recovery", destination(args.species, args.kind)):
            check_folder(files, targets[label], label)
        run(Drive(files), targets, **vars(args))
    except (GoogleAuthError, HttpError) as exc:
        raise SystemExit(f"Drive request failed ({type(exc).__name__}). Check authorization and quota.") from None


if __name__ == "__main__":
    main()
