"""Challenge the Locomote stop classifier with scripted residuals on the anatomical T. rex.

Run as a module, redirecting stdout to a CSV. These paired trials use real reset
draws, contact traces and episode decisions. They are neither policy results nor
a certification panel. A repeat at a rotated spawn is still the same seed.
"""

from __future__ import annotations

import csv
import sys
from dataclasses import replace

import numpy as np

from environments.shared.command_tracking_panel import reset_command_family
from environments.shared.config import load_stage_config
from environments.shared.curriculum.command_tracking_gate import (
    STAND_FAMILY,
    WalkThresholds,
    classify_stand_episode,
    panel_measurement,
    reason_key,
    reduce_command_episode,
    thresholds_from_curriculum,
)
from environments.shared.curriculum.stance_heading_gate import HEADING_GRID_DEG
from environments.shared.gait.locomotion_metrics import episode_locomotion_metrics
from environments.shared.gait.morphology import Morphology
from environments.shared.gait.recorder import SubstepContactRecorder
from environments.shared.model_id import ModelId
from environments.shared.reporting.stance_report import SpawnYaw, _apply_spawn_yaw
from environments.tyrannosaurus_rex.anatomical.env import TyrannosaurusRexAnatomicalEnv

MODEL = ModelId("tyrannosaurus_rex", "anatomical")
# (count, spacing, duration in 10 ms steps, peak hip pitch / knee / ankle residuals), sized for physics r13.
# Flexion with ankle compensation shortens a leg. A shallow pulse can displace
# a foot without a debounced touchdown. The deeper pulse lifts it once.
LIFT = (-0.243, 0.363, -0.088)
PULSES = {
    "adjust": (1, 50, 10, LIFT),
    "adjust_pair": (2, 50, 10, LIFT),
    "creep": (20, 34, 12, (-0.057, 0.192, -0.100)),
    "march": (12, 50, 10, LIFT),
    "intermittent": (4, 180, 10, LIFT),
}
POSITIVES = ("zero", "recenter", "adjust", "adjust_pair")
SCRIPTS = ("zero", "recenter", *PULSES)


def stand_actions(env, script):
    """Generator so the recentering controller reads the evolving posture."""
    if env.dt != 0.01:
        raise ValueError("These pulses are sized for the T. rex's 100 Hz controls")
    rolls = [env.model.actuator(f"{side}_hip_roll_act").id for side in ("r", "l")]
    legs = [
        [env.model.actuator(f"{side}_{joint}_act").id for joint in ("hip_pitch", "knee", "ankle")]
        for side in ("r", "l")
    ]
    for step in range(env.max_episode_steps):
        action = np.zeros(env.model.nu, np.float32)
        if script == "recenter":
            action[rolls] = np.clip(2.0 * env._com_lateral_offset(), -0.06, 0.06)
        elif script != "zero":
            count, spacing, duration, amplitude = PULSES[script]
            index, phase = divmod(step - 300, spacing)
            if 0 <= index < count and phase < duration:
                action[legs[index % 2]] = np.asarray(amplitude) * np.sin(np.pi * phase / duration) ** 2
        yield action


def trial(env, recorder, thresholds, *, seed, script, yaw=0.0):
    """As in roll_command_panel, with direct access to the animal for the controller and heading probe."""
    env.reset(seed=seed)
    if yaw:
        _apply_spawn_yaw(env, SpawnYaw(yaw, whole_scene=True))
    heading = env._heading()
    origin = env.data.qpos[:2].copy()
    schedule = env.direction_controller.events
    if (
        schedule[0]["desired_speed"] != 0
        or env.command_config.switch_interval_s - env.command_config.switch_jitter_s <= env.max_episode_steps * env.dt
    ):
        raise ValueError("This challenge requires a natural, single-command stop")
    rows = []
    for step, action in enumerate(stand_actions(env, script), 1):
        _, reward, terminated, truncated, info = env.step(action)
        recorder.end_step(action, float(reward))
        info.update(
            step=step,
            time_s=step * env.dt,
            reward=reward,
            terminated=terminated,
            truncated=truncated,
            course_progress_m=float(np.linalg.norm(env.data.qpos[:2] - origin)),
        )
        rows.append(info)
        if terminated or truncated:
            break
    trace = recorder.end_episode(
        terminated=terminated, truncated=truncated, termination_reason=info.get("termination_reason") or ""
    )
    gait = episode_locomotion_metrics(trace)
    episode = reduce_command_episode(
        rows,
        episode=0,
        seed=seed,
        dt=env.dt,
        horizon=env.max_episode_steps,
        planned_events=schedule,
        initial_heading=heading,
        measurement=panel_measurement(env.command_config, thresholds),
        gait_metrics=gait.as_gait_metrics(),
    )
    legacy = replace(
        thresholds,
        max_stand_displacement_m=None,
        min_stand_all_limb_support_fraction=None,
        max_stand_touchdown_rate=None,
    )

    def verdict(bars):
        return "|".join(reason_key(reason) for reason in classify_stand_episode(episode, bars)) or "pass"

    lean = [abs(row["com_lateral_offset_m"]) for row in rows[gait.window_start_step :]]
    return dict(
        seed=seed,
        noise=env.reset_noise_scale,
        yaw_deg=yaw,
        script=script,
        expect_pass=int(script in POSITIVES),
        steps=episode.length,
        end=episode.termination_reason or "",
        reward=episode.reward,
        hold=episode.stand_hold_fraction,
        settled=int(episode.first_event_settled),
        net_m=gait.window_displacement_m,
        bilateral=gait.all_limb_support_fraction,
        touchdowns_per_foot_s=gait.touchdown_rate,
        mean_abs_lean_m=float(np.mean(lean)) if lean else None,
        before=verdict(legacy),
        after=verdict(thresholds),
    )


def panel():
    stage = load_stage_config(MODEL, "locomote")
    thresholds = thresholds_from_curriculum(stage["curriculum_kwargs"])
    if not isinstance(thresholds, WalkThresholds):
        raise ValueError("Expected the walk profile")
    for split, first, count in (("calibrate", 60101, 8), ("test", 61101, 8), ("clean", 62101, 1)):
        kwargs = stage["env_kwargs"].copy()
        if split == "clean":
            kwargs["reset_noise_scale"] = 0.0
        seeds = [
            i for i in range(first, first + 500) if reset_command_family(kwargs["command_config"], i) == STAND_FAMILY
        ]
        if len(seeds) < count:
            raise ValueError("Not enough natural stand draws")
        with TyrannosaurusRexAnatomicalEnv(**kwargs) as env:
            recorder = SubstepContactRecorder(env, Morphology.from_env(env, MODEL)).attach()
            try:
                for seed in seeds[:count]:
                    headings = HEADING_GRID_DEG if split == "test" and seed == seeds[0] else (0.0,)
                    for yaw in headings:
                        for script in SCRIPTS:
                            yield {
                                "split": split,
                                **trial(env, recorder, thresholds, seed=seed, yaw=yaw, script=script),
                            }
            finally:
                recorder.detach()


if __name__ == "__main__":
    for index, row in enumerate(panel()):
        if index == 0:
            writer = csv.DictWriter(sys.stdout, fieldnames=list(row), lineterminator="\n")
            writer.writeheader()
        writer.writerow({key: round(value, 7) if isinstance(value, float) else value for key, value in row.items()})
