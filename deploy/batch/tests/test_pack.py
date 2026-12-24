"""Supervise independent seed workers without training or a network."""

import json
import subprocess
import sys

import pytest

from deploy.batch import gcs, pack
from deploy.batch.recipe import destination, pack_runs
from deploy.batch.tests.fake_bucket import FakeBucket

SPECIES = "velociraptor_mongoliensis"
TREE = destination(SPECIES, "certify")
RUNS = pack_runs("trial", [42, 43, 44])


def put(bucket, area, run_id, name, payload, tmp_path):
    path = tmp_path / "object"
    path.write_text(json.dumps(payload))
    bucket.upload(f"{gcs.ROOT}/{area}/{TREE}/{run_id}/{name}", path)


class Finished:
    """A worker that has already exited."""

    def __init__(self, code):
        self.wait = lambda: code

    def join(self, timeout):
        pass


@pytest.fixture
def bucket(tmp_path):
    return FakeBucket()


def test_one_failure_leaves_the_other_seeds_running_in_their_own_trees(monkeypatch, tmp_path, capsys, bucket):
    stub = tmp_path / "worker.py"
    # Seed 42 dies at once. The others only finish after they have seen it stop.
    stub.write_text(
        "import os, sys, time\n"
        "from pathlib import Path\n"
        "seed = sys.argv[sys.argv.index('--seed') + 1]\n"
        "root = Path(os.environ['MESOZOIC_LOGS_ROOT'])\n"
        "root.mkdir(parents=True)\n"
        "died = root.parent / 'died'\n"
        "if seed == '42':\n"
        "    died.touch()\n"
        "    sys.exit('broken worker')\n"
        "while not died.exists():\n"
        "    time.sleep(0.01)\n"
        "print(' '.join(sys.argv[1:]))\n"
    )
    popen = subprocess.Popen

    def start(command, **kwargs):
        assert command[:3] == [sys.executable, "-m", "deploy.batch.worker"]
        return popen([sys.executable, str(stub), *command[3:]], **kwargs)

    monkeypatch.setenv("MESOZOIC_LOGS_ROOT", str(tmp_path / "logs"))
    monkeypatch.setattr(pack.subprocess, "Popen", start)
    assert not pack.run(lambda: bucket, RUNS, TREE, ["--species", SPECIES, "--trunk-from", ""])
    output = capsys.readouterr().out
    assert "[seed 42] broken worker" in output and "Seed 42 · trial-s42 · unfinished (exit code 1)" in output
    for seed in (43, 44):
        assert f"[seed {seed}] --species {SPECIES} --trunk-from  --seed {seed} --run-id trial-s{seed}\n" in output
    assert {path.name for path in (tmp_path / "logs").iterdir()} == {"died", *RUNS.values()}


def test_resume_continues_only_unfinished_seeds(monkeypatch, tmp_path, capsys, bucket):
    put(bucket, "logs", "trial-s42", gcs.MANIFEST, {"status": "failed"}, tmp_path)
    put(bucket, "recovery", "trial-s43", "1-100000.zip", {}, tmp_path)
    started = {}

    def start(seed, run_id, args):
        started[seed] = args
        put(bucket, "logs", run_id, gcs.MANIFEST, {"status": "complete"}, tmp_path)
        return Finished(0), Finished(0)

    monkeypatch.setattr(pack, "_start", start)
    assert not pack.run(lambda: bucket, RUNS, TREE, ["--image", "unit"], resume=True)
    # Seed 44 never saved anything, so it starts over instead of failing to restore.
    assert started == {43: ["--image", "unit", "--resume"], 44: ["--image", "unit"]}
    output = capsys.readouterr().out
    assert "Seed 42 already finished (failed)" in output and "did not pass (failed)" in output
    assert "Seed 44 has no saved progress" in output and "Seed 43 has no" not in output
    assert "2 of 3 seeds passed" in output


@pytest.mark.parametrize(
    "statuses, codes, passed, success",
    [
        (["complete"] * 3, [0, 0, 0], 3, True),
        (["complete", "failed", "partial"], [0, 1, 1], 1, False),
        (["complete", "complete", None], [0, 0, -9], 2, False),
        # The run is published and certified, but its replication recount failed.
        (["complete"] * 3, [0, 0, 1], 3, False),
    ],
)
def test_success_requires_every_seed(monkeypatch, tmp_path, capsys, bucket, statuses, codes, passed, success):
    outcomes = dict(zip(RUNS, zip(statuses, codes)))

    def start(seed, run_id, args):
        status, code = outcomes[seed]
        if status:
            put(bucket, "logs", run_id, gcs.MANIFEST, {"status": status}, tmp_path)
        return Finished(code), Finished(code)

    monkeypatch.setattr(pack, "_start", start)
    assert pack.run(lambda: bucket, RUNS, TREE, []) is success
    assert f"{passed} of 3 seeds passed" in capsys.readouterr().out


@pytest.mark.parametrize("success", [True, False])
def test_command_line_forwards_the_recipe(monkeypatch, success):
    calls = []
    monkeypatch.setenv("GCS_BUCKET", "test-bucket")
    monkeypatch.setattr(pack, "run", lambda connect, *args, **kwargs: calls.append((*args, kwargs)) or success)
    options = ["--image", "sha256:abc", "--behavior", "locomote", "--trunk-from", "", "--eval-freq", "50000"]
    argv = ["pack", "--species", SPECIES, "--seeds", "42", "43", "--kind", "quick_test", "--run-id", "trial"]
    monkeypatch.setattr("sys.argv", [*argv, *options, "--resume"])
    if success:
        pack.main()
    else:
        with pytest.raises(SystemExit) as error:
            pack.main()
        assert error.value.code == 1
    ((runs, tree, args, kwargs),) = calls
    assert runs == {42: "trial-s42", 43: "trial-s43"} and tree == destination(SPECIES, "quick_test")
    assert args == ["--species", SPECIES, "--kind", "quick_test", *options] and kwargs == {"resume": True}
