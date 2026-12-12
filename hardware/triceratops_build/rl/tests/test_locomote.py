"""Build-stage command, actuator, and training checks for the 60 cm Triceratops."""

import csv
import json
import sys

import numpy as np
import pytest
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from hardware.triceratops_build.rl.hold import hold_env
from hardware.triceratops_build.rl.trike_checkpoints import save_pair
from hardware.triceratops_build.validation60 import train_locomote
from hardware.triceratops_build.validation60.locomote import COMMANDS, HOLD_SCALE, WALK_SCALE, make_env
from hardware.triceratops_build.validation60.locomote_eval import CASES

ZERO = np.zeros(12)


def test_one_request_and_moving_tracking_window():
    with make_env() as env:
        obs, initial = env.reset(seed=1202, options={"command_target": (0.13, 0.1125)})
        assert obs.shape == (60,) and env.action_space.shape == (12,)
        assert env.max_episode_steps * env.dt == 20 and env.window.size == 55
        assert initial["desired_speed"] == 0.1125
        assert initial["desired_heading"] == pytest.approx(env._heading + 0.13)
        with pytest.raises(ValueError, match="single command"):
            env.set_command_target(0, 0)
        env.set_cruise_fraction(0.25)  # a training update must leave the current request intact
        errors, events = [], set()
        for _ in range(env.max_episode_steps):
            _, reward, failed, done, info = env.step(ZERO)
            assert not failed and reward == info["reward_total"]
            assert info["desired_speed"] == initial["desired_speed"]
            assert info["desired_heading"] == initial["desired_heading"]
            events.add(info["command_event_id"])
            errors.append(
                [
                    info["actual_v_x"] - info["command_v_x"],
                    info["actual_v_y"],
                    info["actual_yaw_rate"] - info["command_yaw_rate"],
                ]
            )
        assert done and len(events) == 1
        vx, vy, yaw = np.mean(errors[-55:], axis=0)
        np.testing.assert_allclose(info["tracking_error_v"], np.hypot(vx, vy))
        np.testing.assert_allclose(info["tracking_error_yaw"], abs(yaw))
        assert info["r_track"] == pytest.approx(2.5 * np.exp(-(vx**2 + vy**2) / 0.0375**2 - (yaw / 0.15) ** 2))


def test_ramp_changes_speed_only_on_reset():
    with make_env(training=True) as env:
        assert COMMANDS.stop_probability == 0.15 and COMMANDS.switch_interval_s > 20
        assert env.cfg.delay_steps_fixed is None and env.cfg.delay_steps_range == (0, 20)
        assert env.cfg.mass_scale_whole_range == (0.9, 1.1) and env.cfg.payload_kg_range == (0, 1)
        moving = []
        for seed in range(171, 195):
            env.set_cruise_fraction(COMMANDS.cruise_ramp_start_fraction)
            _, early = env.reset(seed=seed)
            env.set_cruise_fraction(1)
            _, full = env.reset(seed=seed)
            speed = full["desired_speed"]
            moving.append(speed > 0)
            assert speed == 0 or 0.075 <= speed <= 0.15
            assert early["desired_speed"] == pytest.approx(0.25 * speed)
            assert early["desired_heading"] == full["desired_heading"]
            assert abs(full["desired_heading"] - env._heading) <= 0.26
        assert any(moving) and not all(moving)


@pytest.mark.parametrize("guided,refined", [(False, False), (True, False), (True, True)])
def test_stands_park_guidance_and_restore_servo_gains(guided, refined):
    with make_env(guided=guided, refined=refined) as env:
        m, legs = env.model, env._leg_act
        for speed in (0.1125, 0.0, 0.1125):
            obs, _ = env.reset(seed=1202, options={"command_target": (0.13, speed)})
            assert not len(env.window)
            kp = 285 if speed and refined else 150
            expected = kp * env.factors["kp_scale"][legs]
            np.testing.assert_allclose(m.actuator_gainprm[legs, 0], expected)
            np.testing.assert_allclose(m.actuator_biasprm[legs, 1], -expected)
            np.testing.assert_allclose(m.actuator_biasprm[legs, 2], -5)
            np.testing.assert_array_equal(env._action_scale, WALK_SCALE if speed else HOLD_SCALE)
            if not speed:
                np.testing.assert_array_equal(obs[56:], 0)
            for tick in range(30):
                _, _, failed, done, info = env.step(ZERO)
                assert not failed and not done and info["expression"] == "neutral"
                assert not info["turn_in_place"]
                if speed or tick < 25:
                    assert all(v == 0 for k, v in info.items() if k.startswith("r_hold_"))
                else:
                    assert info["r_hold_torque"] < 0
                    assert info["tracking_error_v"] == pytest.approx(info["actual_speed"])
            if guided and speed:
                assert np.max(np.abs(env.leg_ctrl())) > 0.01
            else:
                np.testing.assert_array_equal(env.leg_ctrl(), env._ctrl_neutral)


def test_cli_requires_source_and_validates_saved_stage(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="guidance"):
        make_env(refined=True)
    out = tmp_path / "run"
    args = ["train_locomote", "--out", str(out), "--refined"]
    monkeypatch.setattr(sys, "argv", args)
    with pytest.raises(SystemExit) as exc:
        train_locomote.main()
    assert exc.value.code == 2 and not out.exists()

    # Build a tiny local hold pair and run the real command line with a short budget.
    with hold_env(residuals=True) as env:
        vec = VecNormalize(DummyVecEnv([lambda: env]))
        policy = dict(net_arch=[128, 128], activation_fn=torch.nn.ELU)
        parent = PPO("MlpPolicy", vec, policy_kwargs=policy, device="cpu", seed=71, n_steps=8, batch_size=8, n_epochs=1)
        parent.learn(8)
        _, ok = save_pair(parent, vec, tmp_path / "checkpoints")
        assert ok
        (tmp_path / "run_record.json").write_text(json.dumps({"settings": {"env_config": env.cfg.to_dict()}}))
    monkeypatch.setattr(train_locomote, "STEPS", 32)
    monkeypatch.setattr(train_locomote, "RAMP", 16)
    monkeypatch.setattr(train_locomote, "SETTINGS", dict(n_steps=8, batch_size=8, n_epochs=1))
    monkeypatch.setattr(train_locomote, "CASES", CASES[:1])
    monkeypatch.setattr(sys, "argv", [*args, "--hold", str(tmp_path)])
    train_locomote.main()
    record = json.loads((out / "run_record.json").read_text())
    assert record["guided"] and record["refined"] and record["hold"]["source_steps"] == 8
    assert record["steps"] == 32 and len(record["requests"]) == 2
    assert all(0 <= speed <= 0.15 / 4 for speed, _ in record["requests"])
    with (out / "eval.csv").open() as stream:
        (row,) = csv.DictReader(stream)
        assert int(row["seed"]) == CASES[0][0]
    with make_env(guided=True) as wrong:
        with pytest.raises(ValueError, match="interface"):
            train_locomote.load_policy(out, wrong)
    (out / "vecnormalize.pkl").write_bytes(b"mismatched statistics")
    with make_env(guided=True, refined=True) as correct:
        with pytest.raises(ValueError, match="checkpoint pair"):
            train_locomote.load_policy(out, correct)
