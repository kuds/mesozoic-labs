"""Run the session's real storage step with an isolated kernel per test fixture."""

from dataclasses import fields
from datetime import datetime
from typing import Any
from unittest.mock import patch

from notebook_support.sb3.curriculum import Curriculum
from notebook_support.sb3.session import Runtime, TrainingConfig, TrainingSession


def execute_storage(namespace: dict[str, Any]) -> Curriculum:
    """Repeat configuration and run opening, retaining the kernel even on refusal."""
    session = TrainingSession(
        namespace["repo_root"], in_colab=namespace["IN_COLAB"], repo_ref=namespace.get("REPO_REF", "main")
    )
    session.runtime = namespace.setdefault("runtime", Runtime())
    options = {
        field.name: namespace[field.name.upper()] for field in fields(TrainingConfig) if field.name.upper() in namespace
    }
    session.configure(TrainingConfig(**options))
    assert session.model_id == namespace["MODEL_ID"]
    steps = Curriculum(session)
    with patch("notebook_support.sb3.curriculum.datetime", namespace.get("datetime", datetime)):
        try:
            steps.open_run()
        finally:
            if session.runtime.run_dir is not None:
                namespace.update(RUN_DIR=session.runtime.run_dir, _ACTIVE_RUN_ID=session.runtime.active_run_id)
    assert steps.run_dir == session.runtime.run_dir
    namespace.update(
        LOG_BASE=steps.log_base,
        TRUNK_DIR=steps.trunk_dir,
        AUTO_TRUNK=steps.auto_trunk,
        RUNS_ON_DRIVE=steps.runs_on_drive,
    )
    return steps
