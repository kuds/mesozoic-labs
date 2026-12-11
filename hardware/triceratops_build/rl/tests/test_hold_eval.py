"""Matched policy evaluation on the neutral 60 cm build."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from hardware.triceratops_build.validation60 import hold_eval
from hardware.triceratops_build.validation60.hold_check import trial


def test_zero_policy_matches_basic_hold():
    observations = []

    def zero(obs):
        observations.append(obs)
        return np.zeros(12)

    row = trial(901, seconds=1, policy=zero)
    assert row.pop("touchdowns") == 0
    assert row == trial(901, seconds=1)
    assert np.shape(observations) == (50, 57)
    assert np.all(np.asarray(observations)[:, -1] == 0)


@pytest.mark.parametrize("action", [None, np.zeros((1, 12)), np.zeros(11), np.full(12, np.nan), np.full(12, np.inf)])
def test_invalid_policy_action_is_rejected(action):
    with pytest.raises(ValueError, match="finite action of shape"):
        trial(seconds=1, policy=lambda obs: action)


def test_moving_leg_counts_only_repeat_landings_after_settling():
    leg = np.array([-1] * 3 + [0] * 9)
    actions = (leg if i // 8 % 2 == 0 else -leg for i in range(75))
    landings = []

    def record(env, info):
        landings.append(info["touchdowns"])
        assert env.command_speed == 0 and info["expression"] == "neutral"
        assert env.cfg.push_prob == 0
        np.testing.assert_allclose(env._action_scale, [0.03, 0.06, 0.06] * 4)

    row = trial(904, seconds=1.5, policy=lambda obs: next(actions), on_step=record)
    assert not row["passed"] and row["min_feet"] < 4
    assert sum(landings[:25]) > 0
    assert row["touchdowns"] == sum(landings[25:]) > 0


def write_record(folder, **changes):
    config = json.loads(Path(hold_eval.__file__).with_name("neutral_hold.json").read_text())
    record = hold_eval.evaluate.TrikeEnvConfig.from_dict(config).to_dict()
    record["model_path"] = "/training/models/trike60_C_closed_capsule_fore128.xml"
    record.update(changes)
    (folder / "run_record.json").write_text(json.dumps({"settings": {"env_config": record}}))


def test_missing_record_is_rejected_before_loading_checkpoint(tmp_path):
    with pytest.raises(ValueError, match="run_record.json"):
        next(hold_eval.run(tmp_path))


@pytest.mark.parametrize(
    "key,value",
    [
        ("model_path", "other.xml"),
        ("expression_mode", "auto"),
        ("command_zero_prob", 0.1),
        ("command_mode", "heading"),
        ("phase_clock_hz", 1.5),
        ("obs_ankle_angles", True),
        ("obs_privileged_lin_vel", True),
        ("obs_foot_loads", True),
        ("action_scale_roll", 0.15),
        ("action_scale_pitch", 0.4),
        ("action_scale_flexion", 0.4),
        ("action_filter_hz", 0.0),
        ("frame_skip", 10),
    ],
)
def test_incompatible_record_is_rejected_before_loading_checkpoint(tmp_path, key, value):
    write_record(tmp_path, **{key: value})
    with pytest.raises(ValueError, match=key):
        next(hold_eval.run(tmp_path))


def test_checkpoint_must_also_have_matching_spaces(tmp_path, monkeypatch):
    write_record(tmp_path)
    model = SimpleNamespace(observation_space=SimpleNamespace(shape=(68,)), action_space=SimpleNamespace(shape=(12,)))
    monkeypatch.setattr(hold_eval.evaluate, "resolve_checkpoint", lambda args: ("weights", "stats", 2048, tmp_path))
    monkeypatch.setattr(hold_eval.evaluate, "make_policy", lambda *args, **kwargs: SimpleNamespace(model=model))
    with pytest.raises(ValueError, match="57 observations"):
        next(hold_eval.run(tmp_path))


def test_paired_trials_use_frozen_policy_and_fixed_schedule(monkeypatch, tmp_path):
    def resolve(args):
        assert args.run_dir == str(tmp_path)
        return "weights", "stats", 2048, tmp_path

    def make(weights, stats, env, deterministic):
        assert (weights, stats, deterministic) == ("weights", "stats", True)
        assert env.observation_space.shape == (57,)
        assert env.cfg.push_prob == 0 and env.cfg.episode_seconds == 12
        policy.model = env
        return policy

    def run_trial(seed, force, seconds, **kwargs):
        assert kwargs["policy"] is policy
        return dict(seed=seed, push_N=force, seconds=seconds)

    write_record(tmp_path)
    policy = SimpleNamespace()
    monkeypatch.setattr(hold_eval.evaluate, "resolve_checkpoint", resolve)
    monkeypatch.setattr(hold_eval.evaluate, "make_policy", make)
    monkeypatch.setattr(hold_eval, "trial", run_trial)
    rows = list(hold_eval.run(tmp_path))
    assert rows == [
        dict(policy="ppo", steps=2048, seed=seed, push_N=force, seconds=12)
        for force in (0, 10, 20)
        for seed in (600, 901, 902, 903, 904, 905)
    ]
