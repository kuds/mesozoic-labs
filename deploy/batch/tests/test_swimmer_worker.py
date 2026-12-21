"""Run the real Batch command and storage boundary with an offline swimmer trainer."""

import json
import sys
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

import pytest

from deploy.batch import launch, swimmers, worker
from deploy.batch.tests.fake_bucket import FakeBucket
from deploy.batch.tests.fake_drive import FakeDrive
from environments.shared.file_io import sha256_hex
from notebook_support.sb3 import cli, marine_training
from notebook_support.sb3.session import TrainingSession

DEPLOY = launch.Deployment("test-project", "us-central1", "sha256:" + "a" * 64, bucket="test-bucket")


@pytest.mark.parametrize("species", marine_training.SPECIES)
@pytest.mark.parametrize("behavior", marine_training.BEHAVIORS)
@pytest.mark.parametrize("seed", [42, 60, 80])
def test_batch_agrees_with_cli_and_notebook(monkeypatch, tmp_path, species, behavior, seed):
    seen = []
    monkeypatch.setattr(TrainingSession, "run", lambda s: seen.append(s.config))
    monkeypatch.setattr(TrainingSession, "report", Mock())
    monkeypatch.setattr(worker, "training_logs_root", lambda: tmp_path)
    monkeypatch.setattr(worker.Bucket, "connect", lambda _: FakeBucket())
    monkeypatch.setenv("GCS_BUCKET", DEPLOY.bucket)
    monkeypatch.delenv("MESO_DRIVE", raising=False)
    monkeypatch.setattr(swimmers, "_verify", Mock())
    monkeypatch.setattr(worker.GCSStorage, "snapshot", Mock())
    monkeypatch.setattr(worker.GCSStorage, "publish", Mock())
    spec = launch.job(DEPLOY, species, seed, "screen", "trial", behavior=behavior)
    monkeypatch.setattr(sys, "argv", launch._commands(spec)[1:])
    worker.main()
    cli.run(species, "anatomical", ["--behavior", behavior, "--seed", str(seed)])
    notebook = TrainingSession(tmp_path, in_colab=True)
    notebook.configure_form({}, species=species, embodiment="anatomical", behavior=behavior, seed=seed)
    batch, terminal = seen
    assert batch == terminal == replace(notebook.config, use_google_drive=False, auto_disconnect=False)
    assert batch.checkpoint_interval == 16_384
    assert marine_training.timestep_budget(batch) == (11_000_000 if behavior == "hold" else 5120)


def _finish(session, total, *, target=None):
    root, config = session.swimmer_output, session.config
    session.run_dir = root
    session._phase = "complete"
    root.mkdir(parents=True)
    if config.total_timesteps:
        policy = root / f"{config.behavior}.zip"
        policy.write_bytes(b"updated")
        progress = dict(state="complete", total_decisions=total, target_decisions=target or total)
        (root / "progress.json").write_text(json.dumps(progress))
    else:
        policy = Path(config.checkpoint_path)
    metadata = dict(
        species=config.species,
        behavior=config.behavior,
        total_decisions=total,
        checkpoint_sha256=sha256_hex(policy),
        seeds=[9001, 8006],
        record_forces=True,
    )
    (root / "screen.json").write_text(json.dumps(metadata))
    (root / "reports").mkdir()
    (root / "reports/summary.json").write_text(json.dumps({**metadata, "selected": None}))
    (root / "reports/summary.md").write_text("No eligible checkpoint")


@pytest.mark.parametrize("backend", [FakeBucket, FakeDrive])
def test_warm_start_and_interrupted_job_use_only_remaining_budget(tmp_path, monkeypatch, backend):
    client = backend()
    species = marine_training.SPECIES[0]
    targets = {"recovery": "backup", f"marine/{species}/hold": "hold", f"marine/{species}/recover": "recover"}
    monkeypatch.setattr(worker, "training_logs_root", lambda: root)
    monkeypatch.setattr(worker, "publish_counts", Mock(side_effect=AssertionError))
    args = dict(species=species, seed=42, kind="screen", image="offline")

    def train(session):
        session.open_run()
        config = session.config
        if config.behavior == "hold" and config.total_timesteps:
            return _finish(session, 4096)
        policy = Path(config.checkpoint_path)
        if config.total_timesteps == 0:
            assert policy.read_bytes() == b"updated"
            return _finish(session, 4096)
        if not session.saved:
            assert config.total_timesteps == 2048 and policy.read_bytes() == b"updated"
            file = "checkpoints/recover-4608.zip"
            (session.storage.run / "checkpoints").mkdir(parents=True)
            (session.storage.run / file).write_bytes(b"periodic")
            # The latest progress is one rollout past the saved checkpoint.
            session.observe("recover", dict(latest_checkpoint=file, state="training", steps=5120, target=6144))
            raise InterruptedError
        assert session.saved == 512 and config.total_timesteps == 1536 and policy.read_bytes() == b"periodic"
        _finish(session, 6144)

    monkeypatch.setattr(worker.WorkerSession, "run", train)
    root = tmp_path / "first"
    worker.run(client, targets, **args, run_id="parent", swimmer_options={"total_timesteps": 4096})
    source = {"checkpoint_path": "hold/parent/hold.zip"}
    worker.run(client, targets, **args, run_id="evaluate", swimmer_options={**source, "total_timesteps": 0})
    args.update(
        run_id="trial", behavior="recover", swimmer_options={**source, "total_timesteps": 2048, "checkpoint_every": 512}
    )
    with pytest.raises(InterruptedError):
        worker.run(client, targets, **args)
    root = tmp_path / "replacement"
    with pytest.raises(RuntimeError, match="original"):
        worker.run(client, targets, **{**args, "seed": 60}, resume=True)
    worker.run(client, targets, **args, resume=True)
    run = root / f"marine/{species}/recover/trial"
    assert json.loads((run / "batch.json").read_text())["resumed_after"] == 512
    assert (run / "recover.zip").read_bytes() == b"updated"
    if backend is FakeBucket:
        assert list(client.data)[-1].endswith("recover/trial/reports/summary.json")
    else:
        assert client.child("recover", "trial")


def test_missing_final_policy_blocks_publication(tmp_path, monkeypatch):
    client = FakeBucket()
    monkeypatch.setattr(worker, "training_logs_root", lambda: tmp_path)

    def train(session):
        session.open_run()
        _finish(session, 512)
        (session.storage.run / "hold.zip").write_bytes(b"changed")

    monkeypatch.setattr(worker.WorkerSession, "run", train)
    with pytest.raises(ValueError, match="mismatched final"):
        worker.run(
            client,
            None,
            species=marine_training.SPECIES[0],
            seed=42,
            kind="screen",
            image="offline",
            run_id="trial",
            swimmer_options={"total_timesteps": 512},
        )
    assert not client.data


def test_final_snapshot_counts_completed_rollout_without_parent_steps(tmp_path, monkeypatch):
    client = FakeBucket()
    monkeypatch.setattr(worker, "training_logs_root", lambda: tmp_path)

    def train(session):
        session.open_run()
        _finish(session, 512, target=500)

    monkeypatch.setattr(worker.WorkerSession, "run", train)
    worker.run(
        client,
        None,
        species=marine_training.SPECIES[0],
        seed=42,
        kind="screen",
        image="offline",
        run_id="trial",
        swimmer_options={"total_timesteps": 500},
    )
    assert client.list("mesozoic-labs/recovery/")[0]["name"].endswith("-512.zip")
