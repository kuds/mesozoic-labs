"""Exercise bootstrap without calling Google Cloud."""

import subprocess
from pathlib import Path

import pytest

SETUP = Path(__file__).resolve().parents[1] / "setup.sh"
MOCK = """
exec 3>&1
gcloud() {
    echo "$*" >&3
    if [[ " $* " == *" describe "* ]]; then
        case "$STATE" in
            missing) echo NOT_FOUND >&2; return 1 ;;
            denied) echo PERMISSION_DENIED >&2; return 1 ;;
            foreign) echo unrelated ;;
            owned) if [[ "$1" == artifacts ]]; then printf 'meso-batch-training\\tDOCKER\\n'
                   else echo meso-batch-training; fi ;;
        esac
    fi
}
source "$1"
"""


def setup(state, project="test-project"):
    return subprocess.run(
        ["bash", "-c", MOCK, "test", SETUP],
        env={"PROJECT_ID": project, "STATE": state},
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
