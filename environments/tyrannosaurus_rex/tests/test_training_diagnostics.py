"""Audit additive reward accounting on the real simulator, before VecNormalize.

The scripted actor supplies a full quiet episode, one stock reference walk
(Locomote only) and a saturated fall to the SB3 evaluation loop. Feed those
same steps to the rollout logger so the two different denominators are
independently checkable from the simulator's scalar.
"""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import MagicMock

import gymnasium as gym
import numpy as np
import pytest

from environments.shared.config import build_env, load_stage_config
from environments.shared.curriculum.command_evaluation import command_evaluation_plan
from environments.shared.diagnostics import DiagnosticsCallback, with_terminal_reward
from environments.shared.eval_diagnostics import build_stage_evaluation_callbacks
from environments.shared.model_id import ModelId
from environments.tyrannosaurus_rex.scripts.reference_walk import ReferenceWalk

MODEL = ModelId("tyrannosaurus_rex", "anatomical")
SEED = 88107  # stand, cruise, cruise with the configured stop probability


def measure(stage, directory):
    pytest.importorskip("stable_baselines3")
    from stable_baselines3.common.monitor import Monitor
    from stable_baselines3.common.vec_env import DummyVecEnv

    config = load_stage_config(MODEL, stage)
    plan = None
    if stage == "locomote":
        # The reference walk's own speed.
        command = replace(
            config["env_kwargs"]["command_config"], speed_range=(0.586, 0.586), initial_heading_offset_max=0
        )
        config["env_kwargs"]["command_config"] = command
        plan = command_evaluation_plan(command, SEED, 3)
        assert plan.families == ("stand", "cruise", "cruise")
    env = build_env(MODEL, stage, **config["env_kwargs"])
    count = 3 if plan else 2
    episodes = []
    rewards = []
    residuals = []
    terms = defaultdict(list)

    class Capture(gym.Wrapper):
        def step(self, action):
            obs, scalar, terminal, truncated, info = self.env.step(action)
            assert scalar == info["reward_total"]
            independent = math.fsum(v for k, v in info.items() if k.startswith("reward_") and k != "reward_total")
            if terminal:
                independent += env.fall_penalty
            residuals.append(abs(scalar - independent))
            for key, value in info.items():
                if key.startswith("reward_") and key != "reward_total":
                    terms[key].append(value)
            rewards.append(scalar)
            done = terminal or truncated
            rollout.locals = {"infos": [info], "dones": [done]}
            rollout._on_step()
            if done:
                episodes.append(
                    {
                        "steps": len(rewards),
                        "end": info.get("termination_reason", "time_limit"),
                        "terminal_charge": env.fall_penalty if terminal else 0,
                        "return": math.fsum(rewards),
                    }
                )
                rewards.clear()
            return obs, scalar, terminal, truncated, info

    def predict(obs, **kwargs):
        if not episodes:
            action = np.zeros(env.action_space.shape, np.float32)
        elif len(episodes) == count - 1:
            # On r13 full positive actions lunge ahead at the commanded speed for 10 of their 22 steps.
            action = -np.ones(env.action_space.shape, np.float32)
        else:
            nonlocal walker
            if walker is None:
                walker = ReferenceWalk(env)
            action = walker.action(env.data, env.dt)
        return action[None], None

    walker = None
    vec = DummyVecEnv([lambda: Monitor(Capture(env))])
    try:
        model = SimpleNamespace(
            num_timesteps=1,
            predict=predict,
            logger=MagicMock(),
            get_env=lambda: vec,
            get_vec_normalize_env=lambda: None,
        )
        evaluation, progress = build_stage_evaluation_callbacks(
            vec,
            stage=stage,
            stage_config=config,
            command_evaluation=plan,
            evaluation_seed=None if plan else SEED,
            gate_progress_dir=directory,
            log_path=str(directory),
            eval_freq=1,
            n_eval_episodes=count,
            verbose=0,
        )
        rollout = DiagnosticsCallback(log_dir=directory)
        for callback in (evaluation, progress, rollout):
            callback.init_callback(model)
        assert evaluation.on_step() and progress.on_step()
        steps = sum(e["steps"] for e in episodes)
        rollout.num_timesteps = steps
        rollout._on_rollout_end()
    finally:
        vec.close()

    def read_terms(name, prefix):
        with np.load(directory / name) as data:
            return {
                k.removeprefix(prefix): float(data[k][0])
                for k in data
                if k.startswith(prefix) and np.isfinite(data[k][0])
            }

    means = read_terms("diagnostics.npz", "reward_")
    totals = read_terms("gate_progress.npz", "term_")
    families = {
        family: read_terms("gate_progress.npz", family + "_") for family in ("stand", "cruise") if plan is not None
    }
    writes = {call.args[0]: call.args[1] for call in model.logger.record.call_args_list}
    for key, value in means.items():
        assert writes[f"diagnostics/reward_{key}"] == pytest.approx(value)
    for key, value in totals.items():
        assert writes[f"reward_terms/eval_{key}"] == pytest.approx(value)
    return {
        "episodes": episodes,
        "max_step_error": max(residuals),
        "old_component_sum_per_step": sum(float(np.mean(values)) for values in terms.values()),
        "rollout_per_step": means,
        "eval_per_episode": totals,
        "families": families,
    }


@pytest.mark.parametrize("stage", ["hold", "locomote"])
def test_reward_accounting(tmp_path, stage):
    result = measure(stage, tmp_path)
    episodes = result["episodes"]
    assert all(e["end"] == "time_limit" for e in episodes[:-1])
    assert episodes[-1]["end"] != "time_limit"
    assert result["max_step_error"] < 1e-10
    steps = sum(e["steps"] for e in episodes)
    reward = math.fsum(e["return"] for e in episodes)
    penalty = -150 if stage == "locomote" else -100
    for label, divisor in (("rollout_per_step", steps), ("eval_per_episode", len(episodes))):
        components = result[label]
        assert components["termination"] * divisor == pytest.approx(penalty)
        assert components["total"] * divisor == pytest.approx(reward)
        assert math.fsum(v for k, v in components.items() if k != "total") * divisor == pytest.approx(reward)
    if stage == "locomote":
        assert result["old_component_sum_per_step"] - (reward - penalty) / steps > 0.01
        stand = result["families"]["stand"]
        assert stand["episodes"] == 1 and stand["mean_reward"] == pytest.approx(episodes[0]["return"])
        screen = result["families"]["cruise"]
        assert screen["full_horizon_fraction"] == 0.5
        assert screen["mean_reward"] == pytest.approx((episodes[1]["return"] + episodes[2]["return"]) / 2)
        assert screen["tracking_fraction"] < 0.5
        assert (screen["episodes"], screen["survivors"]) == (2, 1)
        assert screen["tracking_measured"] == 1
        assert screen["tracking_fraction_after_settle"] > 0.8
    else:
        assert not result["families"]


def test_terminal_diagnostic_does_not_charge_a_success_or_timeout():
    info = {"reward_total": 1.0, "termination_reason": "course_complete", "is_success": True}
    assert with_terminal_reward(info)["reward_termination"] == 0.0
    assert (
        with_terminal_reward({"reward_total": 1.0, "TimeLimit.truncated": True, "is_success": False})[
            "reward_termination"
        ]
        == 0.0
    )
    assert "reward_termination" not in info
