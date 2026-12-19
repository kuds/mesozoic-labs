"""Compare the configurations at the training boundary without starting a run."""

from dataclasses import replace
from unittest.mock import Mock

import pytest

from deploy.batch import worker
from environments.shared.config import load_all_stages
from environments.shared.species_names import species_ids
from environments.shared.stage_manifest import load_stage_manifest
from notebook_support.sb3 import cli
from notebook_support.sb3.curriculum import Curriculum
from notebook_support.sb3.session import TrainingSession


@pytest.mark.parametrize("species", species_ids())
@pytest.mark.parametrize("seed", [42, 60, 80])
@pytest.mark.parametrize("resume", [False, True])
@pytest.mark.parametrize("kind", ["certify", "quick_test"])
def test_hold_recipe(species, seed, resume, kind, tmp_path, monkeypatch):
    sessions = []
    monkeypatch.setattr(TrainingSession, "run", lambda session: sessions.append(session))
    monkeypatch.setattr(TrainingSession, "report", Mock())
    monkeypatch.setattr(worker, "training_logs_root", lambda: tmp_path)
    storage = Mock()
    storage.restore.return_value = (10_000, False)
    monkeypatch.setattr(worker, "Storage", Mock(return_value=storage))
    monkeypatch.setattr(worker, "read_bundle_status", lambda _: "complete")
    monkeypatch.setattr(worker, "verify_artifact_manifest", Mock())

    tree = worker.destination(species, kind)
    worker.run(
        None,
        {"recovery": "backup", tree: "target"},
        species=species,
        seed=seed,
        run_id="trial",
        kind=kind,
        image="unit",
        resume=resume,
    )
    mode = "resume" if resume else "train"
    args = ["--mode", mode, "--seed", str(seed), "--run-id", "trial", "--trunk-from", "", "--run-kind", kind]
    quick = kind == "quick_test"
    if quick:
        args.extend(["--checkpoint-every", "10000"])
    cli.run(species, "anatomical", args)
    batch, terminal = sessions
    notebook = TrainingSession(tmp_path, in_colab=True)
    notebook.configure_form(
        {},
        species=species,
        embodiment="anatomical",
        mode=mode,
        seed=seed,
        run_id="trial",
        run_kind=kind,
        trunk_from="",
        checkpoint_every="10000" if quick else "",
    )
    expected = replace(notebook.config, use_google_drive=False, auto_disconnect=False)
    assert batch.config == terminal.config == expected
    assert (expected.behavior, expected.algorithm, expected.n_envs) == ("hold", "ppo", 4)
    assert expected.checkpoint_interval == (10_000 if quick else 100_000)
    curriculum = Curriculum(batch)
    curriculum.stage_configs = load_all_stages(batch.model_id)
    stage = load_stage_manifest(batch.model_id).resolve_behavior("hold")
    assert curriculum.node_budget(stage.reference) == (50_000 if quick else 11_000_000)
