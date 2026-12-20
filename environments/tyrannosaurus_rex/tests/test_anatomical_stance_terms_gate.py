"""The T. rex's stance_terms_gate: when the lateral lean bonus, the stagger penalty and the CoP band pay.

"settle", the constructor default used by Recovery and locomotion, pays them from step stance_width_settle_steps + 1.
Hold uses MST-1 arm M (decision D-D83 (5)). Its "state" option pays the three terms from step 1, keeping the
lean's foot-support gate and the band's per-foot load guard (the stagger has none).

"settle" is an opt-in task option's off value, so it moves no task fingerprint. Explicit settings are recorded. "state"
changes only when the three terms pay: no other term, no info key and no trajectory moves, and the env declares
none of the three as a step gate.
"""

from __future__ import annotations

import inspect
import json

import numpy as np
import pytest

from environments.shared.config import load_stage_config, save_stage_config
from environments.shared.model_id import ModelId
from environments.shared.stage_manifest import load_stage_manifest
from environments.shared.task_fingerprint import stage_task_fingerprint
from environments.tyrannosaurus_rex.anatomical.env import TyrannosaurusRexAnatomicalEnv

TYRANNOSAURUS_REX = ModelId("tyrannosaurus_rex", "anatomical")
TERMS = ("reward_lateral_lean", "reward_stance_stagger", "reward_stance_cop_band")
STEPS = 320


@pytest.fixture(scope="module")
def hold_kwargs():
    """The committed hold stage's env kwargs, which turn all three terms on."""
    kwargs = dict(load_stage_config(TYRANNOSAURUS_REX, "hold")["env_kwargs"])
    assert kwargs["stance_terms_gate"] == "state"
    assert kwargs["stance_width_weight"] == 0.0
    assert kwargs["stance_width_reference"] == "keyframe"
    assert kwargs["reset_noise_scale"] == 0.05
    assert all(kwargs[weight] > 0.0 for weight in ("lateral_lean_weight", "stance_stagger_weight"))
    assert kwargs["stance_cop_band_weight"] > 0.0
    return kwargs


@pytest.fixture(scope="module")
def rollout(hold_kwargs):
    """The hold under "settle" and under "state", same seed, same actions: per step (reward, info, qpos)."""
    envs = [
        TyrannosaurusRexAnatomicalEnv(**{**hold_kwargs, "stance_terms_gate": "settle"}),
        TyrannosaurusRexAnatomicalEnv(**hold_kwargs),
    ]
    try:
        for env in envs:
            env.reset(seed=3052)
        rng = np.random.default_rng(3052)
        rows = []
        for _ in range(STEPS):
            action = rng.uniform(-0.05, 0.05, 15)
            out = []
            for env in envs:
                _, reward, terminated, truncated, info = env.step(action)
                assert not (terminated or truncated)
                out.append((reward, info, env.data.qpos.copy()))
            rows.append(out)
        return envs[0].stance_width_settle_steps, rows
    finally:
        for env in envs:
            env.close()


def _bytes(value) -> bytes:
    return np.float64(value).tobytes()


def test_the_option_defaults_to_settle_and_is_an_opt_in_task_option():
    parameters = inspect.signature(TyrannosaurusRexAnatomicalEnv).parameters
    assert parameters["stance_terms_gate"].default == "settle"
    assert ("stance_terms_gate", "settle", ("stance_terms_gate",)) in TyrannosaurusRexAnatomicalEnv.OPT_IN_TASK_KWARGS


@pytest.mark.parametrize("value", ["none", "State", "", None, 200])
def test_invalid_values_fail_fast(value):
    with pytest.raises(ValueError, match="stance_terms_gate must be one of"):
        TyrannosaurusRexAnatomicalEnv(stance_terms_gate=value)


def test_only_state_changes_the_fingerprint_and_explicit_settings_are_recorded(tmp_path, hold_kwargs):
    omitted = dict(hold_kwargs)
    del omitted["stance_terms_gate"]
    base = stage_task_fingerprint(TYRANNOSAURUS_REX, "hold", env_kwargs=omitted)
    assert "stance_terms_gate" not in base["env"]
    explicit = {**hold_kwargs, "stance_terms_gate": "settle"}
    assert stage_task_fingerprint(TYRANNOSAURUS_REX, "hold", env_kwargs=explicit) == base
    for entry in load_stage_manifest(TYRANNOSAURUS_REX).stages:
        if entry.id == "hold":
            continue
        env_kwargs = {
            **load_stage_config(TYRANNOSAURUS_REX, entry.reference)["env_kwargs"],
            "stance_terms_gate": "settle",
        }
        committed = stage_task_fingerprint(TYRANNOSAURUS_REX, entry.reference)
        assert stage_task_fingerprint(TYRANNOSAURUS_REX, entry.reference, env_kwargs=env_kwargs) == committed, entry.id
    state = stage_task_fingerprint(TYRANNOSAURUS_REX, "hold")
    assert {k: v for k, v in state["env"].items() if k not in base["env"]} == {"stance_terms_gate": "state"}
    assert {k: v for k, v in state["env"].items() if k in base["env"]} == base["env"]
    assert state["task_sha256"] != base["task_sha256"]
    # stage_config.json preserves explicit settings, including a pinned constructor default.
    config = load_stage_config(TYRANNOSAURUS_REX, "hold")
    for label, kwargs in (("omitted", omitted), ("settle", explicit), ("state", hold_kwargs)):
        path = save_stage_config(
            tmp_path / label,
            "hold",
            {**config, "env_kwargs": kwargs},
            "PPO",
            env_class=TyrannosaurusRexAnatomicalEnv,
            model_id=TYRANNOSAURUS_REX,
        )
        weights = json.loads(path.read_text())["reward_weights"]
        if label == "omitted":
            assert "stance_terms_gate" not in weights
        else:
            assert weights["stance_terms_gate"] == label


def test_state_pays_the_three_terms_from_step_one_and_changes_nothing_else(rollout):
    settle, rows = rollout
    assert settle == 200
    early = {term: 0 for term in TERMS}
    unsupported = 0
    for step, ((r_settle, i_settle, q_settle), (r_state, i_state, q_state)) in enumerate(rows, start=1):
        np.testing.assert_array_equal(q_settle, q_state)  # a reward gate never moves the trajectory
        assert list(i_settle) == list(i_state)
        others = [key for key in i_settle if key not in (*TERMS, "reward_total") and isinstance(i_settle[key], float)]
        assert all(_bytes(i_settle[key]) == _bytes(i_state[key]) for key in others), step
        # The lean keeps its support gate under either option.
        supported = i_state["r_foot_terms_supported"] == 1.0 and i_state["l_foot_terms_supported"] == 1.0
        if not supported:
            assert i_state["reward_lateral_lean"] == 0.0
            unsupported += step <= settle
        if step > settle:
            assert _bytes(r_settle) == _bytes(r_state)
            assert all(_bytes(i_settle[term]) == _bytes(i_state[term]) for term in TERMS), step
            continue
        assert all(i_settle[term] == 0.0 for term in TERMS), step
        assert r_state == pytest.approx(r_settle + sum(i_state[term] for term in TERMS), rel=1e-12, abs=1e-12)
        if supported:
            assert i_state["reward_lateral_lean"] == pytest.approx(0.25 * i_state["lateral_lean_quality"], rel=1e-12)
        for term in TERMS:
            early[term] += i_state[term] != 0.0
    # Each term paid on the spawn's settle under "state": the window the step gate used to hide.  The spawn lands
    # in its first steps, so the lean's support gate also closed there (steps 1-3 on this seed).
    assert all(count > 0 for count in early.values()), early
    assert unsupported > 0


def test_state_declares_none_of_the_three_terms():
    for entry in load_stage_manifest(TYRANNOSAURUS_REX).stages:
        kwargs = dict(load_stage_config(TYRANNOSAURUS_REX, entry.reference)["env_kwargs"])
        kwargs.pop("stance_terms_gate", None)
        settle_env = TyrannosaurusRexAnatomicalEnv(**kwargs)
        state_env = TyrannosaurusRexAnatomicalEnv(**kwargs, stance_terms_gate="state")
        keyframe_env = TyrannosaurusRexAnatomicalEnv(
            **{**kwargs, "stance_terms_gate": "state", "stance_width_reference": "keyframe"}
        )
        try:
            declared = [gate.term for gate in settle_env.reward_step_gates()]
            assert set(TERMS) <= set(declared), entry.id
            assert [gate.term for gate in state_env.reward_step_gates()] == [
                term for term in declared if term not in TERMS
            ], entry.id
            assert keyframe_env.reward_step_gates() == (), entry.id
        finally:
            for env in (settle_env, state_env, keyframe_env):
                env.close()
