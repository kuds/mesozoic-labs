"""Each worker publishes alone. A separate recount sees the whole group."""

import json

import pytest

from deploy.batch import replication
from deploy.batch.gcs import GCSStorage
from deploy.batch.recipe import destination
from deploy.batch.storage import Storage
from deploy.batch.tests.fake_bucket import FakeBucket
from deploy.batch.tests.fake_drive import FakeDrive
from environments.shared.reporting import save_result_bundle
from environments.shared.result_bundle import initialize_result_bundle
from environments.shared.run_layout import RunLayout
from environments.shared.stage_manifest import stage_dirname
from environments.shared.tests.conftest import stable_provenance as stable_provenance
from environments.shared.tests.result_bundle_helpers import _complete_bundle_inputs
from environments.shared.tests.test_publish_cell import (
    FIXTURE_PROTOCOL,
    FIXTURE_PUBLICATION,
    _judge,
    _plant,
    _record_seed,
    _sb3_pairs,
)
from environments.shared.tests.test_publish_cell import VELOCIRAPTOR_MONGOLIENSIS as MODEL

pytestmark = pytest.mark.usefixtures("stable_provenance")
TREE = destination(MODEL.species, "certify")


def publish(client, base, name, seed, *, failed=False):
    run = base / name / TREE / name
    common = dict(
        model_id=MODEL,
        algorithm="ppo",
        seed=seed,
        parallel_envs=4,
        hardware="local",
        run_id=name,
        plant_identity=_plant(MODEL).to_dict(),
    )
    initialize_result_bundle(run, **common, **FIXTURE_PROTOCOL)

    def dirname(ref):
        return stage_dirname(MODEL, ref)

    results, configs = _complete_bundle_inputs(run, algorithm="PPO", dirname=dirname, model_id=MODEL, stage_refs=(1,))
    stage = RunLayout(run).stages_dir / dirname(1)
    _sb3_pairs(stage, results[0])
    _record_seed(stage, seed)
    configs[1]["curriculum_kwargs"]["certification_seeds"] = 2
    if failed:
        results[0]["gate_passed"] = results[0]["publication_gate_passed"] = False
    _judge(run, MODEL, results[0], configs[1], dirname)
    save_result_bundle(
        results, stage_configs=configs, run_dir=run, backend="stable-baselines3", **common, **FIXTURE_PUBLICATION
    )
    if isinstance(client, FakeBucket):
        storage = GCSStorage(client, run, {"tree": TREE, "run_id": name})
    else:
        storage = Storage(client, "recovery", "target", run, {})
    storage.open(False)
    storage.publish()
    return storage


@pytest.mark.parametrize("backend", [FakeBucket, FakeDrive])
def test_later_seeds_refresh_existing_counts_without_mutating_archives(tmp_path, backend):
    client = backend()
    first = publish(client, tmp_path, "alpha", 42)
    original = client.data.copy()
    report = replication.recount(client, first.target, MODEL.species)
    initial = report["runs"]["alpha"]["certified_stages"]["hold"]
    assert initial["count"] == 1 and initial["status"] == "provisional"
    replication.publish_counts(first, MODEL.species)
    publish(client, tmp_path, "beta", 60)
    publish(client, tmp_path, "retry", 60)
    third = publish(client, tmp_path, "gamma", 80)
    before = set(client.data)
    replication.publish_counts(third, MODEL.species)
    (key,) = set(client.data) - before
    replication.publish_counts(first, MODEL.species)
    assert set(client.data) - before == {key}
    report = json.loads(client.data[key])
    for run in report["runs"].values():
        hold = run["certified_stages"]["hold"]
        assert hold["count"] == 3 and hold["status"] == "replicated"
        assert {entry["training_seed"] for entry in hold["runs"]} == {42, 60, 80}
    assert original.items() <= client.data.items()
    subset = replication.recount(client, first.target, MODEL.species, run_ids=["alpha", "gamma"])
    assert subset["runs"]["alpha"]["certified_stages"]["hold"]["count"] == 2
    with pytest.raises(ValueError, match="Missing"):
        replication.recount(client, first.target, MODEL.species, run_ids=["alpha", "unknown"])


def test_failed_gate_never_counts(tmp_path):
    bucket = FakeBucket()
    publish(bucket, tmp_path, "alpha", 42)
    publish(bucket, tmp_path, "failed", 60, failed=True)
    result = replication.recount(bucket, TREE, MODEL.species)
    assert result["runs"]["failed"]["certified_stages"] == {}
    assert result["runs"]["alpha"]["certified_stages"]["hold"]["count"] == 1


def test_cli_recounts_after_publication_without_retraining(tmp_path, monkeypatch, capsys):
    bucket = FakeBucket()
    publish(bucket, tmp_path, "alpha", 42)
    original = bucket.data.copy()
    monkeypatch.setenv("GCS_BUCKET", bucket.name)
    monkeypatch.setattr(replication.Bucket, "connect", lambda name: bucket)
    capsys.readouterr()
    monkeypatch.setattr("sys.argv", ["replication", MODEL.species, "alpha"])
    replication.main()
    assert json.loads(capsys.readouterr().out)["runs"]["alpha"]["seed"] == 42
    assert original == bucket.data
    monkeypatch.setattr("sys.argv", ["replication", MODEL.species, "--save"])
    replication.main()
    (key,) = set(bucket.data) - set(original)
    assert key.startswith(f"mesozoic-labs/replication/{TREE}/")
