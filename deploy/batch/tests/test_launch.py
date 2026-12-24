"""Exercise the Batch command without credentials or a network."""

import json
from dataclasses import replace
from unittest.mock import Mock

import pytest

from deploy.batch import launch

DEPLOY = launch.Deployment("test-project", "us-central1", "sha256:" + "a" * 64, "3")
SPECIES = "velociraptor_mongoliensis"
SWIMMER = "keuppia_levante"
RUN = "meso-" + "b" * 20


@pytest.fixture
def cli(monkeypatch):
    monkeypatch.setenv("PROJECT_ID", DEPLOY.project)
    monkeypatch.delenv("REGION", raising=False)
    monkeypatch.setenv("IMAGE_DIGEST", DEPLOY.digest)
    monkeypatch.setenv("SECRET_VERSION", DEPLOY.version)
    monkeypatch.delenv("GCS_BUCKET", raising=False)
    cloud = Mock()
    monkeypatch.setattr(launch.subprocess, "check_output", cloud)

    def invoke(*args):
        monkeypatch.setattr("sys.argv", ["launch", *args])
        launch.main()
        return cloud

    return invoke


def test_default_is_an_offline_preview(cli, capsys):
    cli(SPECIES).assert_not_called()
    output = capsys.readouterr().out
    assert "Preview only" in output and "hold" in output and "certify" in output and "seed 42" in output
    assert "Google Drive" in output and "recovery checkpoints" in output


@pytest.fixture
def gcs(cli, monkeypatch):
    monkeypatch.delenv("SECRET_VERSION")
    monkeypatch.setenv("GCS_BUCKET", "test-bucket")
    return cli


@pytest.mark.parametrize("species", ["nanaimoteuthis_haggarti", SWIMMER])
@pytest.mark.parametrize("behavior", ["hold", "locomote", "follow_direction", "recover"])
def test_swimmer_screens_use_notebook_defaults(cli, capsys, species, behavior):
    flags = [] if behavior == "hold" else ["--behavior", behavior]
    cloud = cli(species, *flags, "--submit")
    body = json.loads(cloud.call_args.kwargs["input"])
    assert body["labels"]["kind"] == "screen" and body["labels"]["behavior"] == behavior
    assert "--trunk-from" not in launch._commands(body)
    assert launch._swimmer_options(body) == {}
    output = capsys.readouterr().out
    assert "checkpoint interval 16,384" in output and "evaluation seeds 9001 8006" in output
    task = body["taskGroups"][0]["taskSpec"]
    policy = body["allocationPolicy"]["instances"][0]["policy"]
    if behavior == "hold":
        assert "11,000,000 additional steps" in output and task["maxRunDuration"] == "345600s"
        assert policy["bootDisk"] == {"type": "pd-balanced", "sizeGb": "100"}
    else:
        assert "5,120 additional steps" in output and task["maxRunDuration"] == "129600s"
        assert "bootDisk" not in policy


@pytest.mark.parametrize("species", [SPECIES, SWIMMER])
def test_save_and_evaluation_intervals_survive_resume(gcs, capsys, species):
    cloud = gcs(species, "--checkpoint-every", "50000", "--eval-freq", "50000", "--submit")
    body = json.loads(cloud.call_args.kwargs["input"])
    assert "50,000" in capsys.readouterr().out
    if species == SWIMMER:
        config = launch.screen_config(species, 42, "hold", launch._swimmer_options(body))
        assert config.eval_freq == config.checkpoint_interval == 50_000
    else:
        assert launch._commands(body)[-4:] == ["--checkpoint-every", "50000", "--eval-freq", "50000"]
    cloud.return_value = json.dumps({**body, "status": {"state": "FAILED"}})
    gcs("--resume", body["labels"]["run"] + "-0", "--submit")
    launch._commands(body).append("--resume")
    assert json.loads(cloud.call_args.kwargs["input"]) == body


def test_swimmer_submit_and_resume_preserve_screen_controls(gcs):
    checkpoint = "hold/prior/checkpoints/hold-16384.zip"
    cloud = gcs(
        SWIMMER,
        "--behavior=recover",
        "--seed=60",
        f"--checkpoint-path={checkpoint}",
        "--total-timesteps=4096",
        "--checkpoint-every=1024",
        "--eval-seeds=12 13",
        "--eval-workers=1",
        "--no-record-forces",
        "--allow-plant-change",
        "--submit",
    )
    body = json.loads(cloud.call_args.kwargs["input"])
    assert body["labels"]["seed"] == "60"
    config = launch.screen_config(SWIMMER, 60, "recover", launch._swimmer_options(body))
    assert config.checkpoint_path == checkpoint and config.total_timesteps == 4096
    assert config.checkpoint_interval == 1024 and config.eval_seeds == "12 13" and config.eval_workers == 1
    assert not config.record_forces and config.allow_plant_change
    cloud.return_value = json.dumps({**body, "status": {"state": "FAILED"}})
    gcs("--resume", body["labels"]["run"] + "-0", "--submit")
    launch._commands(body).append("--resume")
    assert json.loads(cloud.call_args.kwargs["input"]) == body


def test_swimmer_evaluation_only_preview(gcs, capsys):
    gcs(SWIMMER, "--checkpoint-path", "hold/prior/hold", "--total-timesteps", "0").assert_not_called()
    assert "0 additional steps" in capsys.readouterr().out


@pytest.mark.parametrize(
    "args",
    [
        (SPECIES, "--no-record-forces"),
        (SPECIES, "--checkpoint-every", "0"),
        (SPECIES, "--eval-freq", "-1"),
        (SPECIES, "--eval-freq", "0"),
        (SWIMMER, "--checkpoint-every", "50000", "--eval-freq", "100000"),
        ("--resume", RUN + "-0", "--eval-freq", "50000"),
        ("--resume", RUN + "-0", "--checkpoint-every", "50000"),
        (SPECIES, "--total-timesteps", "512"),
        (SWIMMER, "--quick-test"),
        (SWIMMER, "--trunk-from", "auto"),
        (SWIMMER, "--eval-workers", "0"),
        (SWIMMER, "--eval-seeds", "1 1"),
        (SWIMMER, "--eval-seeds", "42"),
        (SWIMMER, "--total-timesteps", "0"),
        (SWIMMER, "--checkpoint-path", "hold/../hold.zip"),
        (SWIMMER, "--behavior", "recover", "--checkpoint-path", "hold/prior/hold.zip", "--total-timesteps", "0"),
        ("--resume", RUN + "-0", "--eval-workers", "2"),
    ],
)
def test_invalid_options_never_reach_cloud(cli, args):
    cloud = cli(SPECIES)
    with pytest.raises(SystemExit):
        cli(*args, "--submit")
    cloud.assert_not_called()


def test_gcs_launch_and_resume_preserve_bucket_and_recipe(gcs, capsys):
    cloud = gcs(SPECIES, "--behavior", "follow", "--trunk-from", "walk", "--submit")
    body = json.loads(cloud.call_args.kwargs["input"])
    task = body["taskGroups"][0]["taskSpec"]
    assert task["environment"] == {"variables": {"GCS_BUCKET": "test-bucket"}}
    assert "meso-drive" not in cloud.call_args.kwargs["input"]
    account = body["allocationPolicy"]["serviceAccount"]
    assert account["email"].startswith("meso-gcs-batch@")
    assert account["scopes"] == ["https://www.googleapis.com/auth/cloud-platform"]
    output = capsys.readouterr().out
    assert "Cloud Storage" in output and "recovery checkpoints" in output and "test-bucket" not in output
    cloud.return_value = json.dumps({**body, "status": {"state": "CANCELLED"}})
    gcs("--resume", body["labels"]["run"] + "-0", "--submit")
    launch._commands(body).append("--resume")
    assert json.loads(cloud.call_args.kwargs["input"]) == body


@pytest.mark.parametrize(
    "flags", [[], ["--quick-test"], ["--behavior", "locomote", "--trunk-from", "hold-run", "--eval-freq", "50000"]]
)
def test_packed_seeds_share_one_vm_and_resume_together(gcs, capsys, flags):
    cloud = gcs(SPECIES, "--seeds", "42", "43", "44", *flags, "--submit")
    body = json.loads(cloud.call_args.kwargs["input"])
    run = body["labels"]["run"]
    assert body["labels"]["seed"] == "42-43-44"
    output = capsys.readouterr().out
    assert "seeds 42 43 44" in output and f"{run}-s42 {run}-s43 {run}-s44" in output
    (group,) = body["taskGroups"]
    assert group["taskCount"] == group["parallelism"] == "1"
    solo = launch.job(
        replace(DEPLOY, version=None, bucket="test-bucket"),
        SPECIES,
        42,
        body["labels"]["kind"],
        run,
        behavior=body["labels"]["behavior"],
        trunk_from=launch._option(body, "--trunk-from"),
        eval_freq=launch._option(body, "--eval-freq"),
    )
    # Every seed trains the same recipe as a job of its own. Only the wrapper and time limit differ.
    command = launch._commands(solo)
    start = command.index("--seed")
    command[start : start + 2] = ["--seeds", "42", "43", "44"]
    command[1] = "deploy.batch.pack"
    solo["taskGroups"][0]["taskSpec"]["maxRunDuration"] = "259200s"
    solo["labels"]["seed"] = "42-43-44"
    assert body == solo
    for attempt in range(2):
        cloud.return_value = json.dumps({**body, "status": {"state": "FAILED"}})
        gcs("--resume", f"{run}-{attempt}", "--submit")
        assert cloud.call_args.args[0][4] == f"{run}-{attempt + 1}"
        body = json.loads(cloud.call_args.kwargs["input"])
        assert launch._commands(body) == [*command, "--resume"]


@pytest.mark.parametrize(
    "args",
    [
        (SPECIES, "--seeds", "42"),
        (SPECIES, "--seeds", "42", "42"),
        (SPECIES, "--seeds", "42", "43", "44", "45"),
        (SPECIES, "--seeds", "42", "-1"),
        (SPECIES, "--seeds", "42", "43", "--seed", "44"),
        (SPECIES, "--seeds", "42", "2042", "--behavior", "recover"),
        (SWIMMER, "--seeds", "42", "43"),
        ("--resume", RUN + "-0", "--seeds", "42", "43"),
    ],
)
def test_invalid_packs_never_reach_cloud(gcs, args):
    cloud = gcs(SPECIES)
    with pytest.raises(SystemExit):
        gcs(*args, "--submit")
    cloud.assert_not_called()


def test_packed_seeds_require_cloud_storage(cli, capsys):
    cloud = cli(SPECIES)
    with pytest.raises(SystemExit):
        cli(SPECIES, "--seeds", "42", "43", "--submit")
    cloud.assert_not_called()
    assert "requires Cloud Storage" in capsys.readouterr().err


def test_final_only_forbids_resume(gcs, capsys):
    cloud = gcs(SPECIES, "--final-only", "--submit")
    original = json.loads(cloud.call_args.kwargs["input"])
    assert "--final-only" in launch._commands(original)
    assert "no resume" in capsys.readouterr().out
    cloud.return_value = json.dumps({**original, "status": {"state": "FAILED"}})
    with pytest.raises(SystemExit):
        gcs("--resume", original["labels"]["run"] + "-0", "--submit")
    assert cloud.call_args.args[0][3] == "describe"
    assert "no recovery checkpoints" in capsys.readouterr().err


@pytest.mark.parametrize(
    "bucket, version, flags",
    [("test-bucket", "3", []), (None, None, []), ("gs://invalid", None, []), (None, "3", ["--final-only"])],
)
def test_storage_selection_fails_closed(cli, monkeypatch, bucket, version, flags):
    cloud = cli(SPECIES)
    if version is None:
        monkeypatch.delenv("SECRET_VERSION")
    if bucket is not None:
        monkeypatch.setenv("GCS_BUCKET", bucket)
    with pytest.raises(SystemExit):
        cli(SPECIES, *flags, "--submit")
    cloud.assert_not_called()


def test_submit_one_pinned_task(cli):
    call = cli(SPECIES, "--quick-test", "--submit").call_args
    command = call.args[0]
    assert command[:4] == ["gcloud", "batch", "jobs", "submit"]
    assert "--config=-" in command
    body = json.loads(call.kwargs["input"])
    assert command[4] == body["labels"]["run"] + "-0"
    (group,) = body["taskGroups"]
    assert group["taskCount"] == group["parallelism"] == "1"
    task = group["taskSpec"]
    assert task["maxRetryCount"] == 0 and task["maxRunDuration"] == "129600s"
    assert task["environment"] == {"secretVariables": {"MESO_DRIVE": DEPLOY.secret}}
    container = task["runnables"][0]["container"]
    assert container["imageUri"] == DEPLOY.image
    assert container["entrypoint"] == "python"
    assert container["commands"][:2] == ["-m", "deploy.batch.worker"]
    assert "quick_test" in container["commands"] and "--resume" not in container["commands"]
    vm = body["allocationPolicy"]
    assert vm["instances"][0]["blockProjectSshKeys"]
    assert vm["instances"][0]["policy"] == {"machineType": "e2-standard-4", "provisioningModel": "STANDARD"}
    assert vm["serviceAccount"]["email"].startswith("meso-batch@")


def previous(state, deploy=DEPLOY):
    original = launch.job(deploy, SPECIES, 60, "quick_test", RUN)
    del original["labels"]["behavior"]  # Existing Hold jobs predate the behavior switch.
    assert "--behavior" not in launch._commands(original) and "--trunk-from" not in launch._commands(original)
    return json.dumps({**original, "status": {"state": state}})


@pytest.mark.parametrize("state", ["CANCELLED", "FAILED"])
def test_resume_preserves_recipe_and_only_allows_one_successor(cli, state):
    cloud = cli(SPECIES)
    cloud.return_value = previous(state)
    cli("--resume", RUN + "-1", "--submit")
    describe, submit = cloud.call_args_list
    assert describe.args[0][3:5] == ["describe", RUN + "-1"]
    assert submit.args[0][3:5] == ["submit", RUN + "-2"]
    assert json.loads(submit.kwargs["input"]) == launch.job(DEPLOY, SPECIES, 60, "quick_test", RUN, resume=True)


@pytest.mark.parametrize(
    ("requested", "behavior", "parent"),
    [
        ("recover", "recover", "hold-run"),
        ("recover", "recover", None),
        ("locomote", "locomote", None),
        ("locomote", "locomote", ""),
        ("follow", "follow_direction", "Locomote_42"),
        ("follow_direction", "follow_direction", "auto"),
    ],
)
def test_submit_and_resume_later_stage(cli, capsys, requested, behavior, parent):
    flags = ["--trunk-from", parent] if parent is not None else []
    if parent == "":
        flags.append("--quick-test")
    cloud = cli(SPECIES, "--behavior", requested, *flags, "--submit")
    original = json.loads(cloud.call_args.kwargs["input"])
    assert original["labels"]["behavior"] == behavior
    command = launch._commands(original)
    expected = "auto" if parent is None else parent
    assert command[-4:] == ["--behavior", behavior, "--trunk-from", expected]
    output = capsys.readouterr().out
    assert behavior in output and (expected or "reuse disabled") in output
    for attempt in range(2):
        cloud.return_value = json.dumps({**original, "status": {"state": "FAILED"}})
        cli("--resume", f"{original['labels']['run']}-{attempt}", "--submit")
        original = json.loads(cloud.call_args.kwargs["input"])
        assert launch._commands(original) == [*command, "--resume"]


@pytest.mark.parametrize(
    "flag", [("--behavior", "hold"), ("--trunk-from", "auto"), ("--trunk-from", ""), ("--final-only",)]
)
def test_resume_refuses_stage_overrides_before_lookup(cli, flag):
    cloud = cli(SPECIES)
    with pytest.raises(SystemExit):
        cli("--resume", RUN + "-0", *flag, "--submit")
    cloud.assert_not_called()


def test_resume_rejects_inconsistent_behavior(cli):
    cloud = cli(SPECIES)
    original = launch.job(DEPLOY, SPECIES, 60, "certify", RUN, behavior="locomote")
    original["labels"]["behavior"] = "follow_direction"
    cloud.return_value = json.dumps({**original, "status": {"state": "FAILED"}})
    with pytest.raises(SystemExit):
        cli("--resume", RUN + "-0", "--submit")
    cloud.assert_called_once()


@pytest.mark.parametrize(
    ("behavior", "parent"),
    [
        ("walk", "auto"),
        ("recover", ""),
        ("recover", "../hold-run"),
        ("hold", "parent"),
        ("locomote", ""),
        ("locomote", "../other"),
        ("follow", "/tmp/run"),
        ("follow_direction", "--submit"),
    ],
)
def test_invalid_recipe_never_submits(cli, behavior, parent):
    cloud = cli(SPECIES)
    with pytest.raises(SystemExit):
        cli(SPECIES, "--behavior", behavior, "--trunk-from", parent, "--submit")
    cloud.assert_not_called()


@pytest.mark.parametrize("state", ["RUNNING", "CANCELLATION_IN_PROGRESS", "SUCCEEDED"])
def test_resume_refuses_nonrecoverable_jobs(cli, state):
    cloud = cli(SPECIES)
    cloud.return_value = previous(state)
    with pytest.raises(SystemExit):
        cli("--resume", RUN + "-0", "--submit")
    cloud.assert_called_once()


@pytest.mark.parametrize(
    "original, change",
    [
        (DEPLOY, {"digest": "sha256:" + "f" * 64}),
        (DEPLOY, {"version": "2"}),
        (replace(DEPLOY, version=None, bucket="test-bucket"), {"bucket": "another-bucket"}),
        (replace(DEPLOY, version=None, bucket="test-bucket"), {"bucket": None, "version": "3"}),
    ],
)
def test_resume_refuses_deployment_changes(monkeypatch, original, change):
    monkeypatch.setattr(launch.Deployment, "gcloud", Mock(return_value=previous("FAILED", original)))
    with pytest.raises(ValueError, match="original deployment"):
        launch.replacement(replace(original, **change), RUN + "-0")


@pytest.mark.parametrize("change", [{"project": ""}, {"region": "../"}, {"digest": "latest"}, {"version": "latest"}])
def test_invalid_settings(change):
    with pytest.raises(ValueError):
        replace(DEPLOY, **change)


@pytest.mark.parametrize("seed", [2042, 3039, 6042, 11042])
def test_recover_rejects_reserved_seeds_before_submission(seed):
    with pytest.raises(ValueError, match="held-out panels"):
        launch.job(DEPLOY, SPECIES, seed, "certify", RUN, behavior="recover")
    launch.job(DEPLOY, SPECIES, seed, "quick_test", RUN, behavior="recover")
