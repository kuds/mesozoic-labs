"""Stationary PPO penalties and the shared Triceratops training and evaluation path."""

import ast
import inspect
import json
import signal
import textwrap

import evaluate
import numpy as np
import pytest
import torch
import train
from hold_ppo import PROBE_OFFSET, HoldPPO, actor_penalties
from stable_baselines3 import PPO
from trike_env import TrikeEnv


def test_only_the_hold_loss_differs_from_pinned_ppo():
    def syntax(source):
        return ast.dump(ast.parse(textwrap.dedent(source)))

    source = inspect.getsource(HoldPPO.train)
    assert source.count("# [hold]") == 1
    stock = "\n".join(line for line in source.splitlines() if "# [hold]" not in line)
    assert syntax(stock) == syntax(inspect.getsource(PPO.train))


def test_linear_actor_penalties_and_private_probes():
    with TrikeEnv() as env:
        model = PPO("MlpPolicy", env, policy_kwargs={"net_arch": []}, n_steps=8, batch_size=8, seed=42, device="cpu")
        obs = torch.randn(5, *env.observation_space.shape)
    actor = model.policy.action_net
    with torch.no_grad():
        actor.bias.fill_(2.0)  # distinguish the Gaussian mean from the clipped command
    probes = torch.Generator().manual_seed(17)
    probe_state = probes.get_state()
    rng = torch.get_rng_state()
    gain, home = actor_penalties(model.policy, obs, probes, with_gain=False)
    assert gain is None and torch.equal(probe_state, probes.get_state())
    torch.testing.assert_close(home, actor(obs).square().mean())
    gain, home = actor_penalties(model.policy, obs, probes, with_gain=True)
    assert torch.equal(rng, torch.get_rng_state())
    w = torch.randn(5, 12, generator=torch.Generator().manual_seed(17))
    torch.testing.assert_close(gain, (w @ actor.weight).square().sum(1).mean())
    (8 * gain + 80 * home).backward()
    expected = 16 * (w.T @ w) @ actor.weight / len(obs) + 160 * actor(obs).T @ obs / (len(obs) * 12)
    torch.testing.assert_close(actor.weight.grad, expected)
    assert model.policy.value_net.weight.grad is None and model.policy.log_std.grad is None


@pytest.mark.parametrize(
    "config,flag,value",
    [
        ({}, "--home-pull-coef", "-1"),
        ({}, "--gain-penalty-coef", "nan"),
        ({}, "--home-pull-coef", "inf"),
        ({"command_zero_prob": 0.5}, "--home-pull-coef", "80"),
        ({"command_mode": "heading"}, "--gain-penalty-coef", "8"),
    ],
)
def test_invalid_hold_refused_before_writing(tmp_path, config, flag, value):
    cfg, out = tmp_path / "env.json", tmp_path / "run"
    cfg.write_text(json.dumps({"command_zero_prob": 1.0, **config}))
    args = ["--out", str(out), "--total-steps", "16", "--env-config", str(cfg), flag, value]
    assert train.main(args) == 2
    assert not out.exists()


@pytest.mark.parametrize("home,gain", [(0, 0), (80, 0), (0, 8), (80, 8)])
def test_hold_train_resume_and_evaluate(tmp_path, home, gain):
    cfg, out = tmp_path / "env.json", tmp_path / "run"
    cfg.write_text(json.dumps({"command_zero_prob": 1.0, "expression_mode": "neutral"}))
    args = ["--out", str(out), "--env-config", str(cfg)] + (
        "--model trike60_C_closed_capsule_fore128 "
        "--n-envs 1 --vec dummy --n-steps 16 --batch-size 8 --net 16,16 --n-epochs 1 "
        "--eval-every 16 --eval-commands 0 --eval-seconds 0.2 --seed 7"
    ).split()
    enabled = bool(home or gain)
    penalties = (["--home-pull-coef", str(home)] if home else []) + (["--gain-penalty-coef", str(gain)] if gain else [])
    mismatch = [] if enabled else ["--home-pull-coef", "80"]
    record_path = out / "run_record.json"
    handlers = {sig: signal.getsignal(sig) for sig in (signal.SIGINT, signal.SIGTERM)}
    try:
        assert train.main(args + penalties + ["--total-steps", "16"]) == 0
        before = record_path.read_bytes()
        resume = args + ["--resume", "--allow-changes", "--total-steps", "32"]
        assert train.main(resume + mismatch) == 2
        assert record_path.read_bytes() == before
        assert train.main(resume + penalties) == 0
    finally:
        for sig, handler in handlers.items():
            signal.signal(sig, handler)

    record = json.loads(record_path.read_text())
    assert len(record["sessions"]) == 2
    for i, session in enumerate(record["sessions"]):
        for fields in (record["settings"], session["args"], session["ppo_in_use"]):
            if enabled:
                assert fields["home_pull_coef"] == home and fields["gain_penalty_coef"] == gain
            else:
                assert not set(train.HOLD_KEYS).intersection(fields)
        assert session["ppo_in_use"].get("probe_seed") == (PROBE_OFFSET + 7 + i * 16 if enabled else None)

    options = evaluate.parse_args(["--run-dir", str(out)])
    weights, stats, steps, run_dir = evaluate.resolve_checkpoint(options)
    assert steps == 32
    with TrikeEnv(evaluate.env_config(options, run_dir)) as env:
        policy = evaluate.make_policy(weights, stats, env, deterministic=True)
        assert type(policy.model) is PPO and hasattr(policy.model, "hold_loss") == enabled
        obs, _ = env.reset(seed=1)
        action = policy(obs)
        assert action.shape == (12,) and np.isfinite(action).all()
