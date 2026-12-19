"""Exercise the publisher with local command doubles and no network."""

import shutil
import subprocess
from pathlib import Path

import pytest

PUBLISH = Path(__file__).resolve().parents[1] / "publish.sh"
DIGEST = "sha256:" + "a" * 64


def publish(tmp_path, outcome="ok", **env):
    batch = tmp_path / "deploy/batch"
    batch.mkdir(parents=True)
    script = shutil.copy(PUBLISH, batch)
    for name, body in {
        tmp_path / "git": "echo revision",
        batch / "build.sh": 'echo "build $*"',
        batch / "smoke.sh": 'echo "test $*"; test "$OUTCOME" != smoke-failed',
        tmp_path / "docker": """
echo "$*" >&2
echo "layer: digest: unrelated"
echo "revision: digest: $DIGEST size: 1024"
test "$OUTCOME" != push-failed
""",
    }.items():
        name.write_text("#!/bin/sh\n" + body)
        name.chmod(0o700)
    return subprocess.run(
        [script],
        capture_output=True,
        text=True,
        env={
            "PROJECT_ID": "test-project",
            "PATH": f"{tmp_path}:/usr/bin:/bin",
            "DIGEST": DIGEST,
            "OUTCOME": outcome,
            **env,
        },
    )


def test_publish_outputs_only_the_digest_from_this_push(tmp_path):
    result = publish(tmp_path)
    assert result.returncode == 0
    assert result.stdout == DIGEST + "\n"
    image = "us-central1-docker.pkg.dev/test-project/meso-train/trainer:revision"
    assert f"build --platform linux/amd64 --load -t {image}\ntest {image}\npush {image}" in result.stderr


@pytest.mark.parametrize("outcome", ["smoke-failed", "push-failed"])
def test_publish_propagates_failures(tmp_path, outcome):
    result = publish(tmp_path, outcome)
    assert result.returncode != 0 and not result.stdout
    if outcome == "smoke-failed":
        assert "push " not in result.stderr


@pytest.mark.parametrize("env", [{"DIGEST": "sha256:short"}, {"REGION": "invalid/host"}, {"PROJECT_ID": ""}])
def test_rejects_missing_or_invalid_values(tmp_path, env):
    result = publish(tmp_path, **env)
    assert result.returncode != 0 and not result.stdout
