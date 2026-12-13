"""Physics-clock robot telemetry on both vectorizers, including the terminal substep."""

from __future__ import annotations

import json
from types import SimpleNamespace

import gymnasium as gym
import mujoco
import numpy as np
import pytest

from environments.shared.config import load_stage_config
from environments.shared.gait.morphology import Morphology
from environments.shared.gait.recorder import SubstepContactRecorder
from environments.shared.gait.robot_health import StreamingLoads, drive_names, evaluation_rows
from environments.shared.model_id import ModelId
from environments.shared.robot_rollout import ROBOT_INFO_KEY, RobotRolloutCallback, RobotRolloutMonitor, RolloutSummary
from environments.shared.species_registry import get_species_config


class _Pulse(gym.Env):
    """Only the final sample of a two-step episode reaches the cap. Rebuild the model every reset."""

    _substep_probe_hook = None
    action_space = observation_space = gym.spaces.Box(-1, 1, (1,), np.float32)

    def __init__(self, fall=True):
        self.fall = fall
        self.episodes = 0

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.episodes += 1
        self.model = mujoco.MjModel.from_xml_string(
            """<mujoco><option timestep=".001"/>
            <worldbody><body><joint name="knee"/><geom size=".1"/></body></worldbody>
            <actuator><position joint="knee" name="knee" forcerange="-10 10"/></actuator></mujoco>"""
        )
        self.model.actuator_forcerange[0, 1] = 8.5 if self.episodes % 2 else 10
        self.data = mujoco.MjData(self.model)
        self.steps = 0
        return np.zeros(1, dtype=np.float32), {}

    def step(self, action):
        self.steps += 1
        done = self.steps == 2
        for i in range(2):
            self.data.actuator_force[0] = 8.5 if done and i == 1 else 0.0
            if self._substep_probe_hook:
                self._substep_probe_hook()
        self.info = {"original": self.steps}
        return np.zeros(1, dtype=np.float32), 1.0, done and self.fall, done and not self.fall, self.info


@pytest.mark.parametrize("species", ["triceratops_horridus", "compsognathus_longipes"])
def test_identical_to_evaluation_and_uninstrumented_rollout(species):
    model_id = ModelId(species, "robot")
    kwargs = dict(load_stage_config(model_id, "hold")["env_kwargs"], max_episode_steps=60)
    make = get_species_config(model_id).env_class
    with make(**kwargs) as control, RobotRolloutMonitor(make(**kwargs)) as monitored:
        base = monitored.unwrapped
        control.set_training_rollouts(True)
        base.set_training_rollouts(True)
        np.testing.assert_equal(control.reset(seed=3042), monitored.reset(seed=3042))
        morphology = Morphology.from_env(base, model_id)
        action = np.zeros(base.model.nu)
        with SubstepContactRecorder(base, morphology, balance=True).record_actuators() as recorder:
            for _ in range(60):
                expected = control.step(action)
                obs, reward, done, timeout, info = monitored.step(action)
                recorder.end_step(action, reward)
                np.testing.assert_equal(expected[:4], (obs, reward, done, timeout))
                if done or timeout:
                    rows = info.pop(ROBOT_INFO_KEY)
                assert list(info) == list(expected[4])
                np.testing.assert_equal(info, expected[4])
                if done or timeout:
                    break
            trace = recorder.end_episode(terminated=done, truncated=timeout)
        assert base.np_random.bit_generator.state == control.np_random.bit_generator.state
        evaluation = evaluation_rows(trace, drive_names(base.model), settle_steps=200)
        assert len(rows) == len(evaluation) == 12
        for actual, reference in zip(rows, evaluation, strict=True):
            for key, value in actual.items():
                if isinstance(value, float):
                    assert value == pytest.approx(reference[key])
                else:
                    assert value == reference[key]


def test_hook_is_scoped_and_underlying_info_unmodified(monkeypatch):
    base = _Pulse()
    wrapped = RobotRolloutMonitor(base)
    wrapped.reset()
    assert wrapped.step([0])[-1] is base.info
    assert "_substep_probe_hook" not in vars(base)
    called = []

    def probe():
        called.append(True)

    base._substep_probe_hook = probe
    with monkeypatch.context() as patch:

        def broken(*args):
            raise RuntimeError("diagnostic failed")

        patch.setattr(StreamingLoads, "sample", broken)
        assert wrapped.step([0])[-1][ROBOT_INFO_KEY] == []
        assert base.info == {"original": 2}
        assert called == [True, True]
        assert base._substep_probe_hook is probe
    wrapped.reset()
    base._substep_probe_hook = broken
    with pytest.raises(RuntimeError, match="diagnostic failed"):
        wrapped.step([0])
    assert base._substep_probe_hook is broken
    wrapped.close()


@pytest.mark.parametrize("subprocess", [False, True])
def test_both_worker_kinds_report_a_fall_and_timeout_before_auto_reset(subprocess):
    pytest.importorskip("stable_baselines3")
    from stable_baselines3.common.monitor import Monitor
    from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

    workers = [lambda: Monitor(RobotRolloutMonitor(_Pulse())), lambda: Monitor(RobotRolloutMonitor(_Pulse(False)))]
    vec = SubprocVecEnv(workers, start_method="spawn") if subprocess else DummyVecEnv(workers)
    try:
        vec.reset()
        for fraction in (1.0, 0.85):
            *_, infos = vec.step(np.zeros((2, 1)))
            assert all(ROBOT_INFO_KEY not in info for info in infos)
            _, _, done, infos = vec.step(np.zeros((2, 1)))
            assert done.all()
            assert [info["TimeLimit.truncated"] for info in infos] == [False, True]
            for info in infos:
                (row,) = info[ROBOT_INFO_KEY]
                assert row["duration_s"] == 0.004
                assert row["peak_fraction"] == fraction
                assert row["near_limit_ms"] == (1.0 if fraction == 1.0 else 0.0)
                assert row["peak_time_s"] == 0.003
                assert row["first_near_limit_s"] == (0.003 if fraction == 1.0 else None)
                json.dumps(row, allow_nan=False)
    finally:
        vec.close()


def test_incomplete_rollout_and_finite_json():
    reporter = RolloutSummary(workers=2)
    valid = dict(actuator="hip", near_limit_ms=5, longest_near_limit_ms=3, peak_fraction=1, rms_nm=float("nan"))
    reporter.add([valid, {}], timesteps=2, full_horizon=True)
    reporter.add(None, worker=1, timesteps=2, full_horizon=False)
    summary = reporter.summary()
    assert summary["coverage"] == 0.0
    assert summary["measured_episodes"] == summary["partial_episodes"] == summary["affected_episodes"] == 1
    assert summary["worst"]["rms_nm"] is None
    assert summary["workers"][1]["affected_episodes"] is None
    json.dumps(summary, allow_nan=False)


def test_bounded_advisories_even_if_logger_fails():
    pytest.importorskip("stable_baselines3")

    def broken_logger(*args, **kwargs):
        raise OSError("log failed")

    model = SimpleNamespace(
        get_env=lambda: SimpleNamespace(num_envs=1), logger=SimpleNamespace(record=broken_logger), num_timesteps=0
    )
    callback = RobotRolloutCallback()
    callback.init_callback(model)
    callback.on_training_start({}, {})
    for step in range(20):
        model.num_timesteps += 5000
        callback.update_locals({"dones": [True], "infos": [{}]})
        assert callback.on_step()
        callback.on_rollout_end()
        if step == 1:
            assert len(callback.progress_warnings) == 2  # coverage and failed writer, repeats throttled
    assert len(callback.progress_warnings) == 8
    assert callback.summary()["worst"] is None
    assert callback.summary()["affected_episodes"] is None
    assert callback.summary()["workers"][0]["episodes"] == 20


@pytest.mark.parametrize("algorithm", ["PPO", "SAC"])
def test_seeded_learning_unchanged_and_worker_coverage(algorithm):
    sb3 = pytest.importorskip("stable_baselines3")
    from stable_baselines3.common.monitor import Monitor
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

    callback = RobotRolloutCallback()

    def train(enabled):
        def make(fall):
            env = _Pulse(fall)
            return Monitor(RobotRolloutMonitor(env) if enabled else env)

        vec = VecNormalize(DummyVecEnv([lambda: make(True), lambda: make(False)]))
        params = (
            dict(n_steps=4, batch_size=4, n_epochs=1)
            if algorithm == "PPO"
            else dict(buffer_size=64, batch_size=4, learning_starts=2)
        )
        try:
            policy = getattr(sb3, algorithm)(
                "MlpPolicy", vec, policy_kwargs=dict(net_arch=[8]), seed=47, device="cpu", **params
            )
            policy.learn(total_timesteps=8, callback=callback if enabled else None)
            return [p.detach().numpy().copy() for p in policy.policy.parameters()] + [
                vec.obs_rms.mean,
                vec.obs_rms.var,
                vec.ret_rms.var,
            ]
        finally:
            vec.close()

    np.testing.assert_equal(train(False), train(True))
    summary = callback.summary()
    assert [worker["episodes"] for worker in summary["workers"]] == [2, 2]
    assert summary["coverage"] == 1.0
    assert summary["full_horizon_episodes"]["episodes"] == summary["failed_episodes"]["episodes"]
    assert len(callback.progress_warnings) == 1
    assert "knee" in callback.progress_warnings[0]["message"]
