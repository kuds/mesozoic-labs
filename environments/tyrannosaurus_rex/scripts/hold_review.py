"""Replay matched T. rex Hold starts. Print episode measurements as CSV, without certifying a policy.

Use --checkpoint to run a local SB3 policy with its own matching statistics in place of the controls.
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections import defaultdict
from collections.abc import Callable
from contextlib import ExitStack
from dataclasses import replace
from typing import Any

import numpy as np

from environments.shared.config import build_env, load_stage_config
from environments.shared.curriculum.stance_gate_v2 import StanceV2Thresholds, classify_stance_episode, reason_key
from environments.shared.curriculum.stance_heading_gate import HEADING_GRID_DEG
from environments.shared.gait.morphology import Morphology
from environments.shared.gait.recorder import SubstepContactRecorder
from environments.shared.gait.reductions import saturated_shares
from environments.shared.gait.stance_metrics import episode_stance_metrics, saturated_actuator, spawn_grace_steps
from environments.shared.model_id import ModelId
from environments.shared.plant_contract import current_plant_identity
from environments.shared.policy_loading import load_sb3_checkpoint
from environments.shared.reporting.stance_report import SpawnYaw, _apply_spawn_yaw
from environments.shared.task_fingerprint import stage_task_fingerprint, validate_model_task
from environments.tyrannosaurus_rex.scripts.reference_walk import ReferenceWalk
from environments.tyrannosaurus_rex.scripts.stand_challenge import stand_actions

MODEL = ModelId("tyrannosaurus_rex", "anatomical")
CONTROLS = ("zero", "balance", "hop", "stomp", "chatter", "reference")
SAMPLE_KEYS = (
    "peak_foot_force_bw",
    "reward_floor_impact",
    "head_tip_z",
    "neck_posture_error",
    "tail_instability",
    "reward_action_jerk",
    "reward_action_saturation",
    "reward_smoothness",
    "reward_energy",
)
GATE_METRICS = (
    "length",
    "reward",
    "spawn_peak_floor_force_bw",
    "spawn_airborne_substeps",
    "settle_peak_floor_force_bw",
    "settle_airborne_substeps",
    "settle_touchdowns",
    "window_peak_floor_force_bw",
    "window_airborne_substeps",
    "all_feet_support",
    "flight_fraction",
    "touchdown_rate",
    "window_displacement_m",
    "min_foot_load_share",
    "min_foot_load_share_windowed",
    "max_sole_tilt_deg",
    "max_sole_corner_lift_m",
    "min_sole_contacts",
    "max_sole_cop_fore_aft",
    "max_foot_cop_fore_aft",
    "max_actuator_saturation_fraction",
    "phantom_support_fraction",
)


def measure(
    env: Any,
    gate: StanceV2Thresholds,
    seed: int,
    yaw: float,
    mode: str,
    predict: Callable[[np.ndarray], np.ndarray] | None = None,
) -> dict[str, Any]:
    """Score the same trajectory under the previous, current and candidate stricter window checks."""
    if (mode == "policy") != (predict is not None) or mode not in (*CONTROLS, "adjust", "policy"):
        raise ValueError("policy mode requires predict and scripted modes must use their own controls")
    env.reset(seed=seed)
    obs = _apply_spawn_yaw(env, SpawnYaw(yaw, whole_scene=True))
    adjust = stand_actions(env, "adjust") if mode == "adjust" else None
    walk = ReferenceWalk(env) if mode == "reference" else None
    knees = [env.model.actuator(f"{side}_knee_act").id for side in ("r", "l")]
    hips = [env.model.actuator(f"{side}_hip_roll_act").id for side in ("r", "l")]
    head = env.model.actuator("head_pitch_act").id
    recorder = SubstepContactRecorder(env, Morphology.from_env(env, MODEL))
    recorder.record_slip().record_joint_limits(env.model.actuator_trnid[:, 0])
    filtered = []
    samples: dict[str, list[float]] = defaultdict(list)
    with recorder:
        for step in range(env.max_episode_steps):
            action = np.zeros(env.model.nu)
            if predict is not None:
                action = np.asarray(predict(obs), dtype=float).ravel()
            elif walk is not None:
                # This controller always tracks world +x, even at a rotated spawn.
                action = walk.action(env.data, env.dt)
            elif adjust is not None:
                action = next(adjust)
            elif mode == "balance":
                action[hips] = np.clip(2.0 * env._com_lateral_offset(), -0.06, 0.06)
            elif mode == "chatter":
                action[head] = (-1.0) ** step
            elif 300 <= step < 302 and mode in ("stomp", "hop"):
                action[knees] = 0.2 if mode == "stomp" else -0.5
            obs, reward, term, trunc, info = env.step(action)
            recorder.end_step(action, reward)
            filtered.append(env._action_filter_state.copy())
            for key in SAMPLE_KEYS:
                samples[key].append(info[key])
            if term or trunc:
                break
        trace = recorder.end_episode(
            terminated=term, truncated=trunc, termination_reason=info.get("termination_reason", "")
        )
    settle = gate.settle_steps
    m = episode_stance_metrics(trace, settle_steps=settle)

    def failures(bars: StanceV2Thresholds) -> str:
        reasons = classify_stance_episode(m, bars, horizon=env.max_episode_steps)
        return "|".join(reason_key(reason) for reason in reasons)

    peak = np.asarray(samples["peak_foot_force_bw"])
    impact = np.asarray(samples["reward_floor_impact"])
    grace = spawn_grace_steps(trace.dt)
    sat = saturated_actuator(trace, settle_steps=settle)
    # Keep post-settle measurements empty on early falls, including the slip quantile.
    assert trace.leg_slip_speed is not None and trace.joint_limit_torque is not None
    slip = trace.leg_slip_speed[settle:]
    slip = slip[np.isfinite(slip)]
    applied = np.asarray(filtered)[settle:]
    return dict(
        control=mode,
        noise=env.reset_noise_scale,
        seed=seed,
        yaw_deg=yaw,
        end=trace.termination_reason or "horizon",
        failures_before=failures(replace(gate, max_window_peak_floor_force_bw=None, max_window_airborne_substeps=None)),
        failures_after=failures(gate),
        failures_with_peak=failures(replace(gate, max_window_peak_floor_force_bw=gate.max_settle_peak_floor_force_bw)),
        **{k: getattr(m, k) for k in GATE_METRICS},
        max_touch_floor_error_bw=np.abs(peak - trace.total_floor_max / trace.body_weight_n).max(),
        spawn_impact=impact[:grace].sum(),
        settle_impact=impact[grace:settle].sum(),
        window_impact=impact[settle:].sum(),
        slip_p95_m_s=np.percentile(slip, 95) if slip.size else None,
        head_min_m=min(samples["head_tip_z"]),
        neck_error_rad=np.mean(samples["neck_posture_error"]),
        tail_speed_rad_s=np.mean(samples["tail_instability"]),
        worst_saturated=env.model.actuator(sat.actuator).name if sat.actuator is not None else "",
        filtered_saturation=float(shares.max()) if (shares := saturated_shares(applied)) is not None else None,
        max_joint_limit_duty=(trace.joint_limit_torque != 0).mean(axis=(0, 1)).max(),
        raw_jerk=np.square(np.diff(trace.action, n=2, axis=0)).sum(),
        filtered_jerk=np.square(np.diff(filtered, n=2, axis=0)).sum(),
        reward_jerk=np.sum(samples["reward_action_jerk"]),
        reward_saturation=np.sum(samples["reward_action_saturation"]),
        reward_smoothness=np.sum(samples["reward_smoothness"]),
        reward_energy=np.sum(samples["reward_energy"]),
    )


def _cell(value: Any) -> Any:
    if isinstance(value, float):
        return f"{value:.7g}" if np.isfinite(value) else ""
    return value


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=[19311, 19312, 19313])
    parser.add_argument("--nominal", action="store_true", help="Only the training heading")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--checkpoint")
    group.add_argument("--controls", choices=(*CONTROLS, "adjust"), nargs="+", default=CONTROLS)
    args = parser.parse_args()
    gate = StanceV2Thresholds.from_curriculum(load_stage_config(MODEL, "hold")["curriculum_kwargs"])
    with ExitStack() as stack:
        predict: Callable[[np.ndarray], np.ndarray] | None = None
        if args.checkpoint:
            identity = current_plant_identity(MODEL)
            actor, stats, _ = load_sb3_checkpoint(
                args.checkpoint, None, lambda: build_env(MODEL, "hold"), plant_identity=identity
            )
            stack.callback(stats.close)
            validate_model_task(
                actor, stage_task_fingerprint(MODEL, "hold", plant_identity=identity), mode="resume_same_stage"
            )

            def predict_policy(obs):
                return actor.predict(stats.normalize_obs(obs), deterministic=True)[0]

            predict = predict_policy

        writer = None
        with build_env(MODEL, "hold") as env:
            starts = [(0.0, args.seeds[0]), *((env.reset_noise_scale, seed) for seed in args.seeds)]
            for noise, seed in starts:
                env.reset_noise_scale = noise
                for yaw in (0.0,) if args.nominal else HEADING_GRID_DEG:
                    for mode in ["policy"] if args.checkpoint else args.controls:
                        row = measure(env, gate, seed, yaw, mode, predict)
                        if writer is None:
                            writer = csv.DictWriter(sys.stdout, fieldnames=list(row), lineterminator="\n")
                            writer.writeheader()
                        writer.writerow({k: _cell(v) for k, v in row.items()})
                        sys.stdout.flush()


if __name__ == "__main__":
    main()
