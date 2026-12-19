"""Exercise bootstrap without calling Google Cloud."""

import json
import os
import subprocess
from pathlib import Path

import pytest

SETUP = Path(__file__).resolve().parents[1] / "setup.sh"
MOCK = """
exec 3>&1
gcloud() {
    echo "$*" >&3
    if [[ "$1 $2 $3" == "artifacts repositories describe" && "$STATE" == "owned" ]]; then
        echo "Encryption: Google-managed key" >&2
        echo "Repository Size: 100MB" >&2
    fi
    if [[ "$1 $2" == "projects describe" ]]; then echo 123; return; fi
    if [[ "$1 $2 $3" == "storage buckets describe" ]]; then
        case "$STATE" in
            missing) echo "gs://example-pilot not found: 404." >&2; return 1 ;;
            bucket_denied) echo PERMISSION_DENIED >&2; return 1 ;;
            *) echo "$BUCKET_DESCRIPTION" ;;
        esac
        return
    fi
    if [[ "$1 $2 $3" == "storage buckets create" ]]; then
        for flag; do
            if [[ $flag == --lifecycle-file=* ]]; then cat "${flag#*=}" >&2; fi
        done
    fi
    if [[ "$1 $2 $3" == "storage managed-folders describe" ]]; then
        case "$STATE" in
            missing|folder_missing) echo "HTTPError 404: Not Found" >&2; return 1 ;;
            folder_denied) echo "HTTPError 403: Forbidden" >&2; return 1 ;;
            folder_foreign) echo unrelated/ ;;
            *) echo mesozoic-labs/ ;;
        esac
        return
    fi
    if [[ " $* " == *" describe "* ]]; then
        case "$STATE" in
            missing) echo NOT_FOUND >&2; return 1 ;;
            denied) echo PERMISSION_DENIED >&2; return 1 ;;
            foreign) echo unrelated ;;
            owned|bucket_denied|folder_*) if [[ "$1" == artifacts ]]; then printf 'meso-batch-training\\tDOCKER\\n'
                   else echo meso-batch-training; fi ;;
        esac
    fi
}
source "$1"
"""


def setup(state, project="test-project", **env):
    return subprocess.run(
        ["bash", "-c", MOCK, "test", SETUP],
        env={"PATH": os.environ["PATH"], "PROJECT_ID": project, "STATE": state, **env},
        capture_output=True,
        text=True,
    )


def test_setup_reuses_resources_and_scopes_access():
    first = setup("missing")
    repeat = setup("owned")
    assert first.returncode == repeat.returncode == 0
    assert first.stdout.count(" create ") == 3
    assert " create " not in repeat.stdout
    assert "versions add" not in first.stdout
    for line in first.stdout.splitlines():
        assert "--project=test-project" in line
    grants = [line for line in first.stdout.splitlines() if "add-iam-policy-binding" in line]
    assert len(grants) == 4
    assert all(line in repeat.stdout for line in grants)
    assert "roles/batch.agentReporter" in grants[0] and "roles/logging.logWriter" in grants[1]
    assert grants[2].startswith("artifacts repositories") and "roles/artifactregistry.reader" in grants[2]
    assert (
        grants[3].startswith("secrets add-iam-policy-binding meso-drive ")
        and "roles/secretmanager.secretAccessor" in grants[3]
    )


@pytest.mark.parametrize("state", ["denied", "foreign"])
def test_setup_fails_closed(state):
    result = setup(state)
    assert result.returncode != 0
    assert " create " not in result.stdout
    assert "add-iam-policy-binding" not in result.stdout


def test_project_is_required():
    result = setup("missing", "")
    assert result.returncode != 0
    assert not result.stdout


BUCKET = "example-pilot"
FOLDER = f"gs://{BUCKET}/mesozoic-labs/"
DESCRIPTION = "meso-batch-training\t123\tus-central1\tTrue\tenforced"


def test_storage_is_private_and_only_recovery_expires():
    first = setup("missing", GCS_BUCKET=BUCKET)
    repeat = setup("owned", GCS_BUCKET=BUCKET, BUCKET_DESCRIPTION=DESCRIPTION)
    assert first.returncode == repeat.returncode == 0
    assert "storage.googleapis.com" in first.stdout
    assert f"storage buckets create gs://{BUCKET} --location=us-central1" in first.stdout
    assert "--labels=managed_by=meso-batch-training" in first.stdout
    assert "--uniform-bucket-level-access --public-access-prevention" in first.stdout
    assert f"storage managed-folders create {FOLDER} " in first.stdout
    assert json.loads(first.stderr) == {
        "rule": [{"action": {"type": "Delete"}, "condition": {"age": 14, "matchesPrefix": ["mesozoic-labs/recovery/"]}}]
    }
    assert " create " not in repeat.stdout and "--lifecycle-file" not in repeat.stdout
    for result in (first, repeat):
        assert all(skip not in result.stdout for skip in ["secret", "drive", "picker"])
        assert f"storage managed-folders describe {FOLDER} --raw --format=value(name)" in result.stdout
        grants = [line for line in result.stdout.splitlines() if "add-iam-policy-binding" in line]
        assert len(grants) == 5
        assert all("--member=serviceAccount:meso-gcs-batch@" in grant for grant in grants)
        for grant, role in zip(grants[3:], ("objectCreator", "objectViewer"), strict=True):
            assert grant.startswith(f"storage managed-folders add-iam-policy-binding {FOLDER} ")
            assert f"--role=roles/storage.{role} " in grant


def test_existing_bucket_gets_only_missing_folder():
    result = setup("folder_missing", GCS_BUCKET=BUCKET, BUCKET_DESCRIPTION=DESCRIPTION)
    assert result.returncode == 0
    assert result.stdout.count(" create ") == 1
    assert f"storage managed-folders create {FOLDER} " in result.stdout
    assert "--lifecycle-file" not in result.stdout


@pytest.mark.parametrize("state", ["folder_denied", "folder_foreign"])
def test_unsafe_folder_refused_before_grants(state):
    result = setup(state, GCS_BUCKET=BUCKET, BUCKET_DESCRIPTION=DESCRIPTION)
    assert result.returncode != 0
    assert " create " not in result.stdout and "add-iam-policy-binding" not in result.stdout


@pytest.mark.parametrize("field", DESCRIPTION.split("\t"))
def test_foreign_or_unsafe_bucket_refused_before_grants(field):
    result = setup("owned", GCS_BUCKET=BUCKET, BUCKET_DESCRIPTION=DESCRIPTION.replace(field, "other"))
    assert result.returncode != 0
    assert " create " not in result.stdout and "add-iam-policy-binding" not in result.stdout


def test_undiscoverable_bucket_does_not_trigger_create():
    result = setup("bucket_denied", GCS_BUCKET=BUCKET)
    assert result.returncode != 0
    assert "PERMISSION_DENIED" in result.stderr
    assert " create " not in result.stdout and "add-iam-policy-binding" not in result.stdout


@pytest.mark.parametrize(
    "env", [{"GCS_BUCKET": ""}, {"GCS_BUCKET": "gs://bad/name"}, {"GCS_BUCKET": BUCKET, "SECRET_VERSION": "1"}]
)
def test_invalid_storage_settings_fail_before_changes(env):
    result = setup("missing", **env)
    assert result.returncode != 0
    assert not result.stdout
