"""The documented PPO entry point for the marine tasks, end to end on its smallest run."""

import json
import sys

import pytest

pytest.importorskip("stable_baselines3")
torch = pytest.importorskip("torch")

from examples.shared import train_marine  # noqa: E402


@pytest.fixture(autouse=True)
def _restore_torch_threads():
    # main() pins PyTorch to one thread for the rest of the process; later tests get their own setting back.
    previous = torch.get_num_threads()
    yield
    torch.set_num_threads(previous)


def test_train_marine_prints_a_complete_report(monkeypatch, capsys):
    # One requested decision trains one whole 2048-decision rollout, which the report must say.
    monkeypatch.setattr(sys, "argv", ["train_marine", "keuppia_levante", "--timesteps", "1", "--seed", "0"])
    train_marine.main()
    report = json.loads(capsys.readouterr().out)
    assert report["task"] == "keuppia_levante" and report["seed"] == 0
    assert report["requested_timesteps"] == 1 and report["timesteps"] == 2048
    episodes = len(train_marine.evaluation_options(train_marine.TASKS["keuppia_levante"]()))
    assert len(report["policy"]) == len(report["scripted"]) == episodes
    assert report["scripted_successes"] == episodes
    assert report["policy_successes"] == sum(row["is_success"] for row in report["policy"])
