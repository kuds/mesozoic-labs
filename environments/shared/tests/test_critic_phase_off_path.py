"""The critic phase's off path is main's: with no ``[ppo] critic_phase`` key, the trainer computes what main computed
at 4c9d5e9b, before the option existed.  Needs stable-baselines3 (the SB3 job).

- On the current T. rex, ``critic_phase_off_scenario.py`` trains the hold stage from scratch, warm-starts the
  locomote stage, and resumes the hold stage. The absent and explicitly disabled switch must produce identical
  training tensors.
  - Anywhere: the phase module is never imported, the stock classes are built, nothing new is recorded, and the
    structure (classes, ``stage_config.json`` key sets and recipe digests, the archives' ``data`` keys) equals the
    one main recorded (``fixtures/critic_phase_off/golden_4c9d5e9b.json``).
- On the archived r10 plant under the golden's original runtime, every rollout buffer, parameter, optimizer tensor,
  normaliser statistic and sidecar is compared bitwise to its capture. Other runtimes report the differing fields.
- In process: the trainer's load path on a stock archive trains bitwise as ``PPO.load`` does.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("stable_baselines3")

from stable_baselines3 import PPO  # noqa: E402
from stable_baselines3.common.monitor import Monitor  # noqa: E402
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize  # noqa: E402

REPOSITORY = Path(__file__).resolve().parents[3]
SCENARIO = Path(__file__).with_name("critic_phase_off_scenario.py")
GOLDEN = Path(__file__).parent / "fixtures" / "critic_phase_off" / "golden_4c9d5e9b.json"
#: The current T. rex observation width (plant_versions note 24: heading-free, no target channels).
CURRENT_OBSERVATION_WIDTH = 59
STOCK = {
    "policy": "stable_baselines3.common.policies.ActorCriticPolicy",
    "rollout_buffer": "stable_baselines3.common.buffers.RolloutBuffer",
    "vec_normalize": "stable_baselines3.common.vec_env.vec_normalize.VecNormalize",
}
#: What later changes record that main at 4c9d5e9b did not, none of it the critic phase's: a same-stage resume into
#: the directory it continues lists its session under ``run.resume_sessions`` (2026-11-24, config.record_resume_session),
#: every stage records its in-training evaluation cadence as ``run.eval_freq`` (2026-11-28, decision D-D79 (4)) and
#: the seed its evaluations restart from as ``run.evaluation_seed`` (2026-11-28, D-D80 (3)), and the six-heading
#: hold stage hands on the pair its certificate's statistic chose (``models/handoff_choice.json``, D-D80 (1); the
#: scenarios evaluate nothing, so the final pair is the only candidate and is chosen without a selection grid).
#: The T. rex Hold gate now records its post-settle airborne limit on both a fresh run (S1) and a resume (S3).
#: Every stage now records its checkpoint cadence as ``run.save_freq`` for interrupted-stage recovery.
ADDED_SINCE_GOLDEN: dict[str, dict[str, list[str]]] = {
    "S1": {
        "run_keys": ["eval_freq", "evaluation_seed", "save_freq"],
        "model_files": ["handoff_choice.json"],
        "curriculum_keys": ["max_window_airborne_substeps"],
    },
    "S2": {"run_keys": ["eval_freq", "evaluation_seed", "save_freq"]},
    "S3": {
        "run_keys": ["eval_freq", "evaluation_seed", "save_freq", "resume_sessions"],
        "model_files": ["handoff_choice.json"],
        "curriculum_keys": ["max_window_airborne_substeps"],
    },
}


@pytest.fixture(scope="module")
def golden() -> dict[str, Any]:
    record: dict[str, Any] = json.loads(GOLDEN.read_text())
    return record


def _run_scenario(tmp_path_factory, *options: str) -> dict[str, Any]:
    out = tmp_path_factory.mktemp("critic_phase_off") / "head.json"
    env = {**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    completed = subprocess.run(
        [sys.executable, "-I", "-B", str(SCENARIO), str(REPOSITORY), str(out), *options],
        env=env,
        capture_output=True,
        text=True,
        timeout=1800,
        check=False,
    )
    assert completed.returncode == 0, completed.stdout[-4000:] + completed.stderr[-4000:]
    result: dict[str, Any] = json.loads(out.read_text())
    return result


@pytest.fixture(scope="module")
def off_run(tmp_path_factory) -> dict[str, Any]:
    return _run_scenario(tmp_path_factory)


def test_the_golden_is_main_s_before_the_option_existed(golden):
    assert golden["source_commit"].startswith("4c9d5e9b")
    assert set(golden["scenarios"]) == {"S1", "S2", "S3"} and golden["phase_module_imported"] is False


def test_the_off_path_never_imports_the_phase_module_and_builds_the_stock_classes(off_run):
    assert off_run["phase_module_imported"] is False
    for name, scenario in off_run["scenarios"].items():
        structure = scenario["structure"]
        assert structure["model"] == "PPO", name  # main's T. rex stages declare no [ppo] symmetry
        assert {key: structure[key] for key in STOCK} == STOCK, name
        # The current T. rex observation: 59 wide since plant_versions note 24 (the golden's r10 plant read 63).
        assert structure["buffer_obs_shape"] == [CURRENT_OBSERVATION_WIDTH], name
        assert structure["archive_policy_module"] == "stable_baselines3.common.policies", name
        assert structure["archive_buffer_module"] == "stable_baselines3.common.buffers", name
        assert structure["archive_buffer_kwargs"] == {}, name
        # Nothing new is recorded: no switch in the table, no drop or reset in the run block, no phase record.
        recorded = (
            structure["hyperparameter_keys"]
            + structure["run_keys"]
            + structure["archive_data_keys"]
            + structure["archive_policy_kwargs"]
        )
        assert not [key for key in recorded if "critic_phase" in key or "warm_start" in key], name


def _d_d62_moves(expected: dict[str, Any], actual: dict[str, Any]) -> dict[str, Any]:
    """The S2 entries decision D-D62 moved, each checked to have moved only as the live-command locomote stage moves
    it."""
    from environments.shared.curriculum.command_tracking_gate import COMMAND_TRACKING_THRESHOLD_KEYS
    from environments.shared.curriculum.cruise_ramp import MODEL_CRUISE_RAMP_ATTRIBUTE

    moved = {key: actual.get(key) for key in set(expected) | set(actual) if expected.get(key) != actual.get(key)}
    if "curriculum_keys" in moved:
        dropped = set(expected["curriculum_keys"]) - set(actual["curriculum_keys"])
        added = set(actual["curriculum_keys"]) - set(expected["curriculum_keys"])
        forward_walk = {"min_avg_reward", "min_avg_episode_length", "min_avg_forward_vel", "required_consecutive"}
        assert dropped <= forward_walk | {"ramp_timesteps", "ramp_start_value"}, dropped
        # The walk gate's bars, and the D-B5 peak warm-up the T. rex locomote stage declares since its live command
        # (the forward locomote stage declared none; decision D-D62 (15)).
        assert added and added <= COMMAND_TRACKING_THRESHOLD_KEYS | {"collapse_peak_warmup_timesteps"}, added
    if "archive_data_keys" in moved:
        assert set(actual["archive_data_keys"]) - set(expected["archive_data_keys"]) == {MODEL_CRUISE_RAMP_ATTRIBUTE}
        assert set(expected["archive_data_keys"]) <= set(actual["archive_data_keys"])
    if "model_files" in moved:
        assert sorted(actual["model_files"]) == sorted([*expected["model_files"], "handoff_choice.json"])
    return moved


def test_the_off_path_records_main_s_structure(off_run, golden):
    import stable_baselines3

    from environments.shared.curriculum.gate_schema import RENAMED_CURRICULUM_KEYS

    if stable_baselines3.__version__ != golden["environment"]["stable_baselines3"]:
        pytest.skip(f"the golden's archive keys are SB3 {golden['environment']['stable_baselines3']}'s")
    for name, scenario in golden["scenarios"].items():
        # Everything but the observation width the current plant's buffer holds (63 on the golden's r10 plant).
        expected = {**scenario["structure"], "buffer_obs_shape": [CURRENT_OBSERVATION_WIDTH]}
        # The golden records the [curriculum] keys of its date; decision D-D82's third change renamed the hold keys
        # since (values unchanged), so they are read through gate_schema.RENAMED_CURRICULUM_KEYS (the fixture is
        # a dated record and is not edited).
        expected["curriculum_keys"] = sorted(
            RENAMED_CURRICULUM_KEYS.get(key, (key, None))[0] for key in expected["curriculum_keys"]
        )
        for field, added in ADDED_SINCE_GOLDEN.get(name, {}).items():
            expected[field] = sorted([*expected[field], *added])
        actual = dict(off_run["scenarios"][name]["structure"])
        if name == "S2":
            # The locomote stage (S2) runs the live command of decision D-D62, which moves four entries and nothing
            # else: its [curriculum] holds the command_tracking/v1 walk gate in place of the forward locomote stage's
            # reward gate and forward-velocity ramp (so the recipe digest moves with it), every checkpoint records the
            # cruise ramp's position, and the stage hands on the pair its gated statistic chose
            # (models/handoff_choice.json).
            moved = _d_d62_moves(expected, actual)
            assert set(moved) == {"curriculum_keys", "hyperparameters_sha256", "archive_data_keys", "model_files"}
            expected = {key: value for key, value in expected.items() if key not in moved}
            actual = {key: value for key, value in actual.items() if key not in moved}
        assert actual == expected, name


def test_the_current_plant_trains_identically_with_the_switch_absent_or_false(off_run, tmp_path_factory):
    explicit = _run_scenario(tmp_path_factory, "--explicit-off")
    for name, result in off_run["scenarios"].items():
        assert explicit["scenarios"][name]["digests"] == result["digests"], name


def test_the_archived_plant_trains_bitwise_as_main_did(off_run, golden, tmp_path_factory):
    differing = sorted(key for key, value in golden["environment"].items() if off_run["environment"].get(key) != value)
    if differing:
        pytest.skip(
            "the golden digests bind the environment they were made in; this one differs in "
            + ", ".join(
                f"{key} ({off_run['environment'].get(key)!r}, golden {golden['environment'][key]!r})"
                for key in differing
            )
        )
    archived = _run_scenario(tmp_path_factory, "--archived-r10")
    mismatched = {
        name: sorted(
            key
            for key in set(scenario["digests"]) | set(archived["scenarios"][name]["digests"])
            if scenario["digests"].get(key) != archived["scenarios"][name]["digests"].get(key)
        )
        for name, scenario in golden["scenarios"].items()
    }
    assert not any(mismatched.values()), mismatched


# ---------------------------------------------------------------------------------------------------- the load path
class ToyEnv(gym.Env):
    """The T. rex interface's shapes (59 observations, 15 actions), random dynamics, 12-step episodes."""

    observation_space = gym.spaces.Box(-np.inf, np.inf, (59,), np.float32)
    action_space = gym.spaces.Box(-1.0, 1.0, (15,), np.float32)

    def __init__(self):
        self._step_count = 0

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self._step_count = 0
        return self.np_random.normal(0.3, 1.5, 59).astype(np.float32), {}

    def step(self, action):
        self._step_count += 1
        obs = self.np_random.normal(0.3, 1.5, 59).astype(np.float32)
        reward = float(-0.1 * np.sum(np.square(action)) + obs[3] * action[4])
        return obs, reward, False, self._step_count >= 12, {"step": self._step_count}


def _venv(seed: int) -> VecNormalize:
    venv = VecNormalize(DummyVecEnv([lambda: Monitor(ToyEnv()) for _ in range(2)]), gamma=0.995)
    venv.seed(seed)
    return venv


_KWARGS: dict[str, Any] = {
    "n_steps": 32,
    "batch_size": 32,
    "n_epochs": 2,
    "gamma": 0.995,
    "learning_rate": 5e-5,
    "target_kl": None,
    "device": "cpu",
}


def _state(model) -> dict[str, np.ndarray]:
    arrays = {f"param/{k}": v.detach().numpy().copy() for k, v in model.policy.state_dict().items()}
    for key, state in model.policy.optimizer.state_dict()["state"].items():
        for name, value in state.items():
            arrays[f"optimizer/{key}/{name}"] = np.asarray(value).copy()
    buffer = model.rollout_buffer
    for name in ("observations", "actions", "rewards", "values", "log_probs", "advantages", "returns"):
        arrays[f"buffer/{name}"] = np.array(getattr(buffer, name), copy=True)
    arrays["num_timesteps"] = np.asarray(model.num_timesteps)
    return arrays


@pytest.mark.parametrize(
    "mode, crosses_edge",
    [("resume_same_stage", False), ("initialize_next_stage", False), ("initialize_next_stage", True)],
    ids=["resume", "no-edge", "edge"],
)
def test_the_trainer_s_load_of_a_stock_archive_trains_bitwise_as_ppo_load(mode, crosses_edge, tmp_path):
    """``_create_or_load_model`` with no phase on a stock archive (the path the warm-start drop and the log-std reset
    sit beside) gives the parameters, optimizer state and rollout buffer of ``PPO.load`` then ``learn``, bitwise."""
    from environments.shared.policy_loading import _ensure_sb3
    from environments.shared.train_base import _create_or_load_model

    parent = PPO("MlpPolicy", _venv(3), seed=3, policy_kwargs={"net_arch": [32, 32], "log_std_init": -1.5}, **_KWARGS)
    parent.learn(total_timesteps=64)
    parent.save(tmp_path / "parent.zip")

    trainer = _create_or_load_model(
        _ensure_sb3(),
        "ppo",
        {**_KWARGS, "seed": 21, "policy_kwargs": {"net_arch": [8]}},  # a loaded model keeps its own architecture
        _venv(21),
        str(tmp_path / "parent.zip"),
        task_load_mode=mode,
        crosses_edge=crosses_edge,
    )
    assert type(trainer) is PPO and "mesozoic_critic_phase" not in vars(trainer)
    trainer.learn(total_timesteps=64, reset_num_timesteps=mode == "initialize_next_stage")
    direct = PPO.load(str(tmp_path / "parent.zip"), env=_venv(21), seed=21, **_KWARGS)
    direct.learn(total_timesteps=64, reset_num_timesteps=mode == "initialize_next_stage")
    a, b = _state(trainer), _state(direct)
    assert a.keys() == b.keys()
    assert [key for key in a if not np.array_equal(a[key], b[key])] == []
