"""Exercise the Batch command without credentials or a network."""

import json
from dataclasses import replace
from unittest.mock import Mock

import pytest

from deploy.batch import launch

DEPLOY = launch.Deployment("test-project", "us-central1", "sha256:" + "a" * 64, "3")
SPECIES = "velociraptor_mongoliensis"
RUN = "meso-" + "b" * 20


@pytest.fixture
def cli(monkeypatch):
    monkeypatch.setenv("PROJECT_ID", DEPLOY.project)
    monkeypatch.delenv("REGION", raising=False)
    monkeypatch.setenv("IMAGE_DIGEST", DEPLOY.digest)
    monkeypatch.setenv("SECRET_VERSION", DEPLOY.version)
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


def previous(state):
    original = launch.job(DEPLOY, SPECIES, 60, "quick_test", RUN)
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


@pytest.mark.parametrize("flag", [("--behavior", "hold"), ("--trunk-from", "auto"), ("--trunk-from", "")])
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
        ("recover", "auto"),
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


@pytest.mark.parametrize("change", [{"digest": "sha256:" + "f" * 64}, {"version": "2"}])
def test_resume_refuses_deployment_changes(monkeypatch, change):
    monkeypatch.setattr(launch.Deployment, "gcloud", Mock(return_value=previous("FAILED")))
    with pytest.raises(ValueError, match="original deployment"):
        launch.replacement(replace(DEPLOY, **change), RUN + "-0")


@pytest.mark.parametrize("change", [{"project": ""}, {"region": "../"}, {"digest": "latest"}, {"version": "latest"}])
def test_invalid_settings(change):
    with pytest.raises(ValueError):
        replace(DEPLOY, **change)
