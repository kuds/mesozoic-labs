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


def test_hold_cli_saves_and_reloads_a_policy_for_paired_screening(tmp_path, monkeypatch, capsys):
    from stable_baselines3 import PPO

    from examples.nanaimoteuthis_haggarti import evaluate_hold, train_hold
    from examples.nanaimoteuthis_haggarti.hold import FinHoldEnv

    # Exercise one real PPO rollout. End only the held-out evaluation trials early.
    original = FinHoldEnv.step

    def short_screen(env, action):
        if env.seed_used == 9001 and env.steps == 2:
            env.data.warning.number[0] = 1
        return original(env, action)

    monkeypatch.setattr(FinHoldEnv, "step", short_screen)
    monkeypatch.setattr(evaluate_hold, "plot_motion", lambda traces, path: None)
    monkeypatch.setattr(
        sys,
        "argv",
        ["train_hold", "--output", str(tmp_path), "--timesteps", "1", "--seed", "42", "--eval-seeds", "9001"],
    )
    train_hold.main()
    screen = json.loads(capsys.readouterr().out)
    assert screen["screen_only"] and screen["policy"]["passed_both"] == 0
    training = json.loads((tmp_path / "training.json").read_text())
    assert training["requested_decisions"] == 1
    policy = PPO.load(tmp_path / "hold.zip", device="cpu")
    assert policy.num_timesteps == training["trained_decisions"] == 512
    assert all(torch.isfinite(p).all() for p in policy.policy.parameters())
    for ms in (4, 1):
        result = screen["policy"]["pairs"][0][f"{ms}ms"]
        assert result["physics_failure"] and result["decisions"] == 3
        trace = json.loads((tmp_path / "evaluation" / f"policy-9001-{ms}ms.json").read_text())
        with FinHoldEnv(timestep_s=ms / 1000) as env:
            obs, _ = env.reset(seed=9001)
            assert policy.predict(obs, deterministic=True)[0].tolist() == trace["actions"][0]
