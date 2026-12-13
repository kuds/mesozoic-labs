"""The robot report survives auto-reset and never changes the learned policy."""

from __future__ import annotations

import csv
import json
from types import SimpleNamespace

import numpy as np
import pytest

from environments.shared.curriculum.command_tracking_gate import CRUISE_FAMILY, STAND_FAMILY
from environments.shared.model_id import ModelId
from environments.shared.robot_eval import ROBOT_LEDGER_FILENAME, RobotEvaluation, summarize_panel

TRIKE = ModelId("triceratops_horridus", "robot")


def test_advisory_repeats_by_drive_and_command_and_recovers(tmp_path):
    pytest.importorskip("mujoco")
    from environments.shared.species_registry import env_class

    health = RobotEvaluation(TRIKE, "locomote", tmp_path, 2042)
    trace = SimpleNamespace(
        dt=0.02,
        frame_skip=20,
        actuator_force_limits=np.tile([-10.0, 10.0], (12, 1)),
        actuator_force_substep=np.zeros((1, 20, 12)),
    )
    scalars = {}
    info = {"TimeLimit.truncated": True, "desired_speed": 0.14}
    with env_class(TRIKE)() as env:
        env.reset(seed=42)

        def panel(step, sample=trace):
            health.capture(sample, env, 0, 0, info, 1)
            health.publish(step, 1, SimpleNamespace(record=scalars.__setitem__))
            return health.latest

        trace.actuator_force_substep[0, 3, :2] = 10
        first = panel(1)
        assert first["worst"]["family"] == CRUISE_FAMILY
        assert first["affected"] == first["completed"]["affected"] == 1
        assert first["worst"]["first_near_limit_s"] == 0.003
        assert first["worst"]["panel_seed"] == 2042
        assert not first["recurring_drives"]
        assert len(panel(2)["recurring_drives"]) == 2
        panel(3)
        assert len(health.progress_warnings) == 2
        assert scalars["robot_eval/longest_near_limit_ms"] == 1
        # A new, shorter hit still names its drive alongside the persistent worst one.
        trace.actuator_force_substep[0, 3, 2] = 10
        assert panel(4)["worst"]["actuator"] == "fl_roll"
        assert "fl_flexion" in health.progress_warnings[-1]["message"]
        info["desired_speed"] = 0.08
        assert not panel(5)["recurring_drives"]
        assert panel(6, None)["measured"] == 0
        assert not panel(7)["recurring_drives"]
        trace.actuator_force_substep.fill(0)
        info["desired_speed"] = 0.0
        stopped = panel(8)
        assert stopped["affected"] == 0
        assert stopped["worst"]["family"] == STAND_FAMILY
        assert health.ledger.write()
    with (tmp_path / ROBOT_LEDGER_FILENAME).open() as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == 8 * 12
    assert json.loads(rows[0]["event_nm_json"])[3] == 10
    assert rows[0]["settled_peak_nm"] == ""
    assert rows[0]["startup_peak_nm"] == "10.0"
    assert rows[0]["effective_upper_nm"] == "10.0"
    assert rows[0]["nominal_upper_nm"] == "21.0"
    assert summarize_panel(rows[:12], episodes=1)["worst"] == first["worst"]
    assert json.dumps(first, allow_nan=False)


def test_real_training_and_resume_robot_ledger(tmp_path, monkeypatch):
    pytest.importorskip("stable_baselines3")
    pytest.importorskip("mujoco")
    import torch
    from stable_baselines3.common.logger import Logger

    from environments.shared import train_base
    from environments.shared.config import load_all_stages
    from environments.shared.eval_diagnostics import StageAwareEvalCallback
    from environments.shared.species_registry import get_species_config

    from .test_curriculum_balance_telemetry import _instrument

    dumps = []
    original_dump = Logger.dump

    def capture_dump(self, step=0):
        if "robot_eval/measured" in self.name_to_value:
            dumps.append((step, self.name_to_value["robot_eval/measured"], "eval/mean_reward" in self.name_to_value))
        return original_dump(self, step)

    monkeypatch.setattr(Logger, "dump", capture_dump)

    def run(folder, enabled):
        with monkeypatch.context() as patch:
            patch.setattr(train_base, "_eval_episodes_for_stage", lambda config: 2)
            if not enabled:
                patch.setattr(StageAwareEvalCallback, "report_extensions", False)
                patch.setenv("MESOZOIC_ROBOT_ROLLOUTS", "0")
            record = {"rollout_add": [], "updates": [], "learn_end": None}
            _instrument(patch, record)
            configs = load_all_stages(TRIKE)
            cfg = configs[1]
            cfg["env_kwargs"]["max_episode_steps"] = 32
            cfg["ppo_kwargs"].update(n_steps=32, batch_size=32, n_epochs=1)
            cfg["curriculum_kwargs"]["stance_report_episodes"] = 1
            model = train_base.train(
                get_species_config(TRIKE),
                configs,
                1,
                total_timesteps=64,
                n_envs=1,
                eval_freq=32,
                save_freq=64,
                seed=42,
                verbose=0,
                output_dir=str(folder),
                use_tensorboard=False,
                post_eval_episodes=0,
            )
            stats = model.get_vec_normalize_env().obs_rms
            return record, stats.mean, stats.var

    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        enabled = tmp_path / "full"
        full = run(enabled, True)
        off = run(tmp_path / "plain", False)
    finally:
        torch.set_num_threads(threads)
    assert dumps == [(32, 2, True), (64, 2, True)]
    assert full[0] == off[0]
    for a, b in zip(full[1:], off[1:]):
        np.testing.assert_array_equal(a, b)
    with np.load(enabled / "evaluations.npz") as a, np.load(tmp_path / "plain" / "evaluations.npz") as b:
        for key in a.files:
            np.testing.assert_array_equal(a[key], b[key])
    report = json.loads((enabled / "progress.json").read_text())["robot_health"]
    assert report["evaluation"]["measured"] == 2
    assert report["training"]["measured_episodes"] == 1
    path = enabled / ROBOT_LEDGER_FILENAME
    with path.open() as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == 2 * 2 * 12
    assert all(r["coverage"] == "measured" for r in rows)
    assert rows[0]["effective_upper_nm"] != rows[12]["effective_upper_nm"]
    assert not (tmp_path / "plain" / ROBOT_LEDGER_FILENAME).exists()
    resumed = object.__new__(StageAwareEvalCallback)
    resumed.robot_health = RobotEvaluation(TRIKE, 1, enabled, None)
    resumed._ledger = SimpleNamespace(seed_prior=lambda *a, **kw: 0, write=lambda: False)
    resumed.seed_prior_record(enabled, max_timesteps=32)
    assert resumed.flush_records()
    assert not resumed.robot_health.progress_warnings
    with path.open() as file:
        assert list(csv.DictReader(file)) == rows[:24]
