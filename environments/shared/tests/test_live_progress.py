"""Interactive training updates must be passive, cumulative and bounded."""

import json
import random
import subprocess
from contextlib import nullcontext
from types import SimpleNamespace

import pytest

from environments.shared import live_progress
from notebook_support.sb3 import marine_training
from notebook_support.sb3.session import TrainingConfig


def test_display_failure_keeps_random_state_and_does_not_interrupt_training(caplog):
    calls = []

    def broken(row):
        calls.append(row)
        random.random()
        raise RuntimeError("display unavailable")

    before = random.getstate()
    notify = live_progress.progress_sink(broken)
    notify({"steps": 1})
    notify({"steps": 2})
    assert random.getstate() == before and calls == [{"steps": 1}]
    assert "display unavailable" in caplog.text


@pytest.mark.parametrize("polls", [0, 2])
def test_background_updates_include_the_final_snapshot_once(tmp_path, monkeypatch, polls):
    """Even a run shorter than one poll interval leaves an observable result."""
    events = []
    config = TrainingConfig(
        species=marine_training.SPECIES[0], embodiment="anatomical", checkpoint_path="hold.zip", total_timesteps=512
    )

    def launch(command, **kwargs):
        from pathlib import Path

        progress = Path(command[command.index("--output") + 1]) / "progress.json"
        progress.parent.mkdir(parents=True)
        process = SimpleNamespace(returncode=None)
        updates = ["training"] * polls + ["complete"]

        def wait(timeout):
            state = updates.pop(0)
            row = dict(state=state, target_decisions=1_024, total_decisions=512, latest_checkpoint=None)
            if not updates:
                row.update(
                    total_decisions=1_024, latest_checkpoint="hold.zip", reward_mean=0.8, decisions_per_second=42
                )
                process.returncode = 0
            progress.write_text(json.dumps(row))
            if updates:
                raise subprocess.TimeoutExpired(command, timeout)

        process.wait = wait
        process.poll = lambda: process.returncode
        return nullcontext(process)

    monkeypatch.setattr(marine_training, "ensure_sources", lambda *a, **kw: None)
    monkeypatch.setattr(subprocess, "Popen", launch)
    marine_training.train(tmp_path, tmp_path / "logs", config, in_colab=False, on_progress=events.append)
    assert [event["steps"] for event in events] == ([512, 1_024] if polls else [1_024])
    assert events[-1] == {
        "state": "complete",
        "unit": "timesteps",
        "steps": 1_024,
        "target": 1_024,
        "reward_mean": 0.8,
        "steps_per_second": 42,
        "latest_checkpoint": "hold.zip",
    }
