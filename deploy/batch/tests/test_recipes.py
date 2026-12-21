"""Compare the configurations at the training boundary without starting a run."""

from dataclasses import replace
from unittest.mock import Mock

import pytest

from deploy.batch import launch, worker
from deploy.batch.tests.fake_bucket import FakeBucket
from environments.shared.config import load_all_stages
from environments.shared.species_names import species_ids
from environments.shared.stage_manifest import load_stage_manifest
from notebook_support.sb3 import cli
from notebook_support.sb3.curriculum import Curriculum
from notebook_support.sb3.session import TrainingSession


@pytest.mark.parametrize("species", species_ids())
@pytest.mark.parametrize("behavior", ["hold", "recover", "locomote", "follow_direction"])
@pytest.mark.parametrize("seed", [42, 60, 80])
@pytest.mark.parametrize("resume", [False, True])
@pytest.mark.parametrize(
    "kind, intervals",
    [("certify", {}), ("quick_test", {}), ("certify", {"checkpoint_every": 50_000, "eval_freq": 50_000})],
)
def test_batch_recipe(species, behavior, seed, resume, kind, intervals, tmp_path, monkeypatch):
    trunk = "" if behavior == "hold" else "certified-parent"
    sessions = []
    monkeypatch.setattr(TrainingSession, "run", lambda session: sessions.append(session))
    monkeypatch.setattr(TrainingSession, "report", Mock())
    monkeypatch.setattr(worker, "training_logs_root", lambda: tmp_path)
    stage_parents = Mock()
    monkeypatch.setattr(worker, "stage_parents", stage_parents)
    monkeypatch.setattr(worker, "read_trunk_record", lambda _: trunk)
    storage = Mock()
    storage.restore.return_value = (10_000, False)
    monkeypatch.setattr(worker, "GCSStorage", Mock(return_value=storage))
    monkeypatch.setattr(worker, "read_bundle_status", lambda _: "complete")
    monkeypatch.setattr(worker, "verify_artifact_manifest", Mock())
    monkeypatch.setattr(worker, "verify_reports", Mock())
    monkeypatch.setattr(worker, "publish_counts", Mock())

    bucket = FakeBucket()
    monkeypatch.setattr(worker.Bucket, "connect", lambda _: bucket)
    monkeypatch.setenv("GCS_BUCKET", bucket.name)
    monkeypatch.delenv("MESO_DRIVE", raising=False)
    spec = launch.job(
        Mock(digest="unit"),
        species,
        seed,
        kind,
        "trial",
        behavior=behavior,
        trunk_from=trunk,
        resume=resume,
        **intervals,
    )
    monkeypatch.setattr("sys.argv", launch._commands(spec)[1:])
    worker.main()
    if trunk:
        tree = worker.destination(species, "certify")
        stage_parents.assert_called_once_with(bucket, tree, tmp_path / tree, trunk)
    else:
        stage_parents.assert_not_called()
    mode = "resume" if resume else "train"
    args = ["--mode", mode, "--seed", str(seed), "--run-id", "trial", "--run-kind", kind]
    args.extend(["--behavior", behavior, "--trunk-from", trunk])
    quick = kind == "quick_test"
    if intervals:
        args.extend(["--checkpoint-every", "50000", "--eval-freq", "50000"])
    cli.run(species, "anatomical", args)
    batch, terminal = sessions
    if quick:
        worker.publish_counts.assert_not_called()
    else:
        worker.publish_counts.assert_called_once_with(storage, species)
    notebook = TrainingSession(tmp_path, in_colab=True)
    notebook.configure_form(
        {},
        species=species,
        embodiment="anatomical",
        behavior=behavior,
        mode=mode,
        seed=seed,
        run_id="trial",
        run_kind=kind,
        trunk_from=trunk,
        checkpoint_every=intervals.get("checkpoint_every", ""),
        eval_freq=intervals.get("eval_freq", ""),
    )
    expected = replace(notebook.config, use_google_drive=False, auto_disconnect=False)
    assert batch.config == terminal.config == expected
    assert (expected.behavior, expected.algorithm, expected.n_envs) == (behavior, "ppo", 4)
    assert expected.trunk_from == trunk
    assert expected.stage_override == (behavior if resume else None)
    assert expected.checkpoint_interval == intervals.get("checkpoint_every", 10_000 if quick else 100_000)
    assert expected.eval_freq == intervals.get("eval_freq")
    curriculum = Curriculum(batch)
    curriculum.stage_configs = load_all_stages(batch.model_id)
    stage = load_stage_manifest(batch.model_id).resolve_behavior(behavior)
    settings = curriculum.stage_configs[stage.reference]["curriculum_kwargs"]
    assert curriculum.node_budget(stage.reference) == (50_000 if quick else settings["timesteps"])
    if behavior == "recover":
        assert stage.warm_start_from == "hold" and settings["gate_kind"] == "recover_quality/v1"
