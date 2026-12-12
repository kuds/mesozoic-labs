"""Stage 2 for the repacked fore128 build. One fixed request on flat ground."""

import json
import tomllib
from pathlib import Path

import numpy as np

from environments.shared.direction_commands import (
    DirectionCommandConfig,
    TrackingWindow,
    gaussian_tracking_reward,
    tracking_metrics,
    tracking_window_sample,
    tracking_window_steps,
    windowed_tracking_metrics,
)
from hardware.triceratops_build.rl.trike_env import MODELS, TrikeEnv, TrikeEnvConfig

from .gait import Gait, smooth, targets

HERE = Path(__file__).resolve().parent
# The build branch calls the stage file locomotion.toml. Main calls it locomote.toml.
RECIPE = HERE.parents[2] / "configs/triceratops_horridus/robot/locomotion.toml"
STAGE = tomllib.loads(RECIPE.read_text())
COMMANDS = DirectionCommandConfig(**{k: v for k, v in STAGE["commands"].items() if k != "mode"})
HOLD_SCALE = np.tile([0.03, 0.06, 0.06], 4)
WALK_SCALE = np.tile([0.15, 0.40, 0.40], 4)


def reference(t, forward, yaw_rate, refined=False):
    """Optional clocked four-beat leg targets, in radians. No simulator state."""
    if forward == 0:
        return np.zeros(12)
    yaw = float(np.clip(yaw_rate, -0.13, 0.13))
    if refined:
        gait = Gait(forward + 0.004, yaw, 1.10, 0.79, 0.027, 0.034, offset=0.003, drop=0.280)
        q = targets(gait, t, smooth(t))
        # Counter the second front-foot lift during diagonal hind swing.
        # Convert 5 mm of lateral motion to opposite left/right roll offsets.
        shift = 0.005 * np.cos(6 * np.pi * t / gait.period + 0.55) * smooth(t)
        q[::3] += shift / np.array([0.242, -0.242, 0.282, -0.282])
        return q
    gait = Gait(0.90 * forward + 0.028, yaw, 1.10, 0.77, 0.030, 0.032, drop=0.282)
    return targets(gait, t, smooth(t))


def config(training):
    base = json.loads((HERE / "neutral_hold.json").read_text())
    cfg = TrikeEnvConfig.from_dict(base)
    env = STAGE["env"]
    return cfg.replace(
        model_path=str(MODELS["trike60_C_closed_capsule_fore128"]),
        episode_seconds=env["max_episode_steps"] * env["timestep"] * env["frame_skip"],
        hold_curriculum=False,
        push_prob=0,
        delay_steps_range=(0, 20),
        delay_steps_fixed=None if training else 10,
        mass_scale_whole_range=tuple(env["randomize_total_mass_scale"]) if training else None,
        payload_kg_range=tuple(env["randomize_payload_kg"]) if training else None,
        command_mode=STAGE["commands"]["mode"],
        cmd_cruise_speed=COMMANDS.cruise_speed,
        cmd_speed_range=COMMANDS.speed_range,
        cmd_stop_probability=COMMANDS.stop_probability,
        cmd_turn_increment_max=0,
        cmd_switch_interval_s=COMMANDS.switch_interval_s,
        cmd_switch_jitter_s=0,
        cmd_turn_in_place=False,
        cmd_speed_scale=COMMANDS.speed_scale,
        cmd_lateral_speed_scale=COMMANDS.lateral_speed_scale,
        cmd_yaw_rate_scale=COMMANDS.yaw_rate_scale,
        cmd_yaw_rate_max=COMMANDS.yaw_rate_max,
        command_zero_prob=COMMANDS.stop_probability,
        action_scale_roll=0.15,
        action_scale_pitch=0.40,
        action_scale_flexion=0.40,
        w_track=0,
        w_track_linear=0,
        w_lateral=0,
        w_yaw_rate=0,
        w_air_time=0,
    )


class Locomote(TrikeEnv):
    """Direct PPO or PPO corrections to the build's analytical walk."""

    def __init__(self, guided=False, training=False, refined=False):
        if refined and not guided:
            raise ValueError("The refined gait requires guidance")
        self.refined = refined
        super().__init__(config(training))
        self.guided = guided
        self._cmd.replace_config(COMMANDS)
        self.window = TrackingWindow(tracking_window_steps(COMMANDS.tracking_window_s, self.dt))
        self.tracking = COMMANDS.tracking_parameters()
        self.set_late_scale(0.0)
        self.set_penalty_scale(0.1)

    def set_cruise_fraction(self, fraction):
        """Only affects the next reset, never changes a request in progress."""
        self._cmd.replace_config(COMMANDS.ramped(fraction))

    def _set_command(self, st):
        self.state = st
        super()._set_command(st)

    def set_command_target(self, heading_world, speed):
        raise ValueError("Locomote takes a single command at reset")

    def reset(self, *, seed=None, options=None):
        self.window.clear()
        obs, info = super().reset(seed=seed, options=options)
        self._action_scale = WALK_SCALE if self.state.heading_active else HOLD_SCALE
        if self.refined and self.state.heading_active:
            # The base reset restores nominal Kp=150 and draws actuator tolerances.
            # Preserve those tolerances and Kd=5. Never change the standing gains.
            self.model.actuator_gainprm[self._leg_act, 0] *= 285 / 150
            self.model.actuator_biasprm[self._leg_act, 1] *= 285 / 150
        info.update(desired_speed=self.state.desired_speed, desired_heading=self.state.desired_heading)
        return obs, info

    def step(self, action):
        executed = self.state
        raw = np.asarray(action, dtype=float)
        if raw.shape != (12,) or not np.isfinite(raw).all():
            raise ValueError("Expected 12 finite leg actions")
        if self.guided and executed.heading_active:
            ref = reference(self._step_count * self.dt, executed.physical[0], executed.physical[2], self.refined)
            raw = (ref + HOLD_SCALE * np.clip(raw, -1, 1)) / WALK_SCALE
        obs, reward, terminated, truncated, info = super().step(raw)
        info["target_clipped"] = bool(np.any(np.abs(raw) > 1))
        # TrikeEnv already reports post-step, body-frame speeds. Reconstruct the
        # world velocity for the shared contract, using the executed request.
        heading = info["actual_heading"]
        c, s = np.cos(heading), np.sin(heading)
        vx, vy = info["forward_speed"], info["lateral_speed"]
        metrics = tracking_metrics(
            executed,
            np.array([c * vx - s * vy, s * vx + c * vy]),
            info["yaw_rate"],
            current_heading=heading,
            **self.tracking["tolerances"],
        )
        means = self.window.push(tracking_window_sample({**info, **metrics}))
        scored = windowed_tracking_metrics(metrics, means, **self.tracking["tolerances"])
        tracking = self.tracking["weight"] * gaussian_tracking_reward(
            scored["tracking_error_v"],
            scored["tracking_error_yaw"],
            velocity_sigma=self.tracking["velocity_sigma"],
            yaw_rate_sigma=self.tracking["yaw_rate_sigma"],
        )
        reward += tracking
        info.update(scored)
        info.update(
            actual_v_x_mean=float(means[0]),
            locomote_tracking_ok=scored["tracking_in_tolerance"],
            r_track=tracking,
            reward_total=reward,
        )
        return obs, reward, terminated, truncated, info


def make_env(guided=False, training=False, refined=False):
    return Locomote(guided=guided, training=training, refined=refined)
