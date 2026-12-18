"""Compare controls on one deterministic reset and disjoint six-heading Hold panels.

Compare --controller balance with --controller uneven to measure the effect
of shifting load while keeping both feet down. Checkpoints require their own frozen VecNormalize.
These diagnostics neither select a checkpoint nor certify a training run.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from environments.allosaurus_fragilis.scripts.reference_walk import ReferenceWalk, _smoothstep
from environments.shared.config import build_env, load_stage_config
from environments.shared.curriculum.stance_gate_v2 import StanceV2Thresholds
from environments.shared.curriculum.stance_heading_gate import (
    HEADING_GRID_DEG,
    STANCE_HEADING_GATE_KIND,
    HeadingEpisode,
    evaluate_stance_heading_gate,
)
from environments.shared.gait.morphology import Morphology
from environments.shared.gait.recorder import SubstepContactRecorder
from environments.shared.gait.reductions import saturated_shares
from environments.shared.gait.stance_metrics import episode_stance_metrics
from environments.shared.model_id import ModelId
from environments.shared.plant_contract import current_plant_identity
from environments.shared.policy_loading import load_sb3_checkpoint
from environments.shared.reporting.formatting import json_safe_metrics
from environments.shared.reporting.stance_report import SpawnYaw, _apply_spawn_yaw

MODEL = ModelId("allosaurus_fragilis", "anatomical")


class AsymmetricBalance(ReferenceWalk):
    """Adversarial balance probe. Shift toward the right outer pad with both feet planted.

    Move the planned pressure centre only, keeping the foot targets fixed in
    the inverse dynamics solve. The 8 cm offset is inside digit IV's 14 cm
    lateral reach. The left foot keeps a small positive allocation so the
    controller still solves for its contact. No writes to state or sensors.
    On the position servos of physics r3 (configs/plant_versions.toml note 28)
    a 0.999 share (transfer 0.499) on the outer pad fell at step 696 of seed 1;
    0.99 stands all 1000 steps with 87% of the steady steps in single support
    by the reward's 4% BW bar.
    """

    load_transfer = 0.49
    lateral_offset_m = 0.08

    def _plan_balance(self):
        self._planning = True
        super()._plan_balance()
        self._planning = False

    def _foot_path(self, time):
        feet, shares, swing = super()._foot_path(time)
        transfer = _smoothstep((time - 0.5) / 3.0)[:, None]
        shares += self.load_transfer * transfer * np.array([1, -1])
        if self._planning and self.lateral_offset_m:
            feet -= (self.lateral_offset_m * transfer)[:, :, None] * self.course[1]
        return feet, shares, swing


class UnevenBalance(AsymmetricBalance):
    """Change only the planned load split. Measure the actual split from floor contacts."""

    load_transfer = 0.475
    lateral_offset_m = 0.0


REFERENCES = {"balance": ReferenceWalk, "walk": ReferenceWalk, "asymmetric": AsymmetricBalance, "uneven": UnevenBalance}


def _max_share(actions):
    """The largest per-motor share of *actions* at ``|a| >= SATURATION_ABS`` (the gate's reduction); None unmeasured."""
    shares = saturated_shares(actions)
    return None if shares is None else float(shares.max())


def _summarize(trace, steps, section):
    """Use touch minima for v1, direct substep contacts for floor loads."""
    rows = steps[section]
    if not rows:
        return None
    loads = trace.support_floor_mean[section].sum(axis=0)
    slip = trace.leg_slip_speed[section]
    slip = slip[np.isfinite(slip)]
    single = [row for row in rows if row["touch_reward_single_support_duty"]]
    return {
        "steps": len(rows),
        "return": float(trace.reward[section].sum()),
        "v1_unsupported": float(np.mean([row["unsupported_duty"] for row in rows])),
        "reward_unsupported": float(np.mean([row["touch_reward_unsupported_duty"] for row in rows])),
        "touch_reward_threshold_n": rows[0]["touch_reward_threshold_n"],
        "reward_single": len(single) / len(rows),
        "alive_plus_posture_single": float(np.mean([r["reward_alive"] + r["reward_posture"] for r in single]))
        if single
        else None,
        "peak_bw": float(trace.total_floor_max[section].max() / trace.body_weight_n),
        "slip_mps_mean": float(slip.mean()) if len(slip) else None,
        "support_impulse_share": dict(zip(trace.support_geom_names, (loads / loads.sum()).tolist(), strict=True))
        if loads.sum()
        else None,
        "max_touch_vs_leg_floor_min_N": float(np.max(np.abs(trace.touch[section] - trace.leg_floor_min[section]))),
        "max_motor_saturation_fraction": _max_share(trace.action[section]),
        "max_drift_m": max(row["drift_distance"] for row in rows),
        "max_tilt_rad": max(row["tilt_angle"] for row in rows),
        "tail_yaw_range_deg": np.degrees(np.ptp(trace.joint_qpos[section, :2], axis=0)).tolist(),
    }


def episode(env, predictor, seed, settle_steps):
    """Summarize a single trial in the unmodified reset pose."""
    summary, _ = _record_episode(env, predictor, seed, settle_steps)
    return summary


def _record_episode(env, predictor, seed, settle_steps, yaw_deg=None):
    """Initialize the controller after the reset and turn so its targets follow the animal."""
    obs, _ = env.reset(seed=seed)
    if yaw_deg is not None:
        obs = _apply_spawn_yaw(env, SpawnYaw(yaw_deg, whole_scene=True))
    if isinstance(predictor, str) and predictor in REFERENCES:
        controller = REFERENCES[predictor](env.model, env.data, walking=predictor == "walk")

        def act(obs):
            return controller.action(env.data)
    elif predictor in ("zero", "poor"):
        constant = np.full(env.action_space.shape, float(predictor == "poor"))

        def act(obs):
            return constant
    else:
        act = predictor
    steps = []
    with SubstepContactRecorder(env, Morphology.from_env(env, MODEL)).record_slip() as recorder:
        while True:
            action = act(obs)
            obs, reward, terminated, truncated, info = env.step(action)
            recorder.end_step(action, reward)
            steps.append(info)
            if terminated or truncated:
                break
        trace = recorder.end_episode(
            terminated=terminated, truncated=truncated, termination_reason=info.get("termination_reason", "")
        )
    summary = {
        "seed": seed,
        "length": len(steps),
        "return": float(trace.reward.sum()),
        "terminated": terminated,
        "truncated": truncated,
        "reason": info.get("termination_reason"),
        "settle": _summarize(trace, steps, slice(None, settle_steps)),
        "steady": _summarize(trace, steps, slice(settle_steps, None)),
    }
    return summary, episode_stance_metrics(trace, settle_steps=settle_steps)


def run(predictor, seed, panels, *, seeds_per_panel=None):
    stage = load_stage_config(MODEL, "hold")
    curriculum = stage["curriculum_kwargs"]
    if curriculum["gate_kind"] != STANCE_HEADING_GATE_KIND:
        raise ValueError(f"The hold audit requires {STANCE_HEADING_GATE_KIND}")
    thresholds = StanceV2Thresholds.from_curriculum(curriculum)
    horizon = stage["env_kwargs"]["max_episode_steps"]
    n = thresholds.min_eval_episodes if seeds_per_panel is None else seeds_per_panel
    if n < 1 or panels < 1:
        raise ValueError("Panel and seed counts must be positive")
    with build_env(MODEL, "hold", reset_noise_scale=0.0) as clean:
        result = {
            "diagnostic_only": True,
            "gate_kind": STANCE_HEADING_GATE_KIND,
            "thresholds": thresholds.declared(),
            "horizon": horizon,
            "clean": episode(clean, predictor, seed, thresholds.settle_steps),
            "noisy_panels": [],
        }
    with build_env(MODEL, "hold") as env:
        for first in range(seed, seed + n * panels, n):
            seeds = range(first, first + n)
            rows = []
            grid = []
            for yaw in HEADING_GRID_DEG:
                for i in seeds:
                    row, metrics = _record_episode(env, predictor, i, thresholds.settle_steps, yaw)
                    rows.append({**row, "yaw_deg": yaw, "floor": metrics.as_row()})
                    grid.append(HeadingEpisode(i, yaw, metrics))
            score = evaluate_stance_heading_gate(
                grid, thresholds, horizon=horizon, seeds=seeds, statue_by_heading={}, control_dt=env.dt
            )
            # Rows and reasons use the same heading-major, seed-minor order.
            reasons = (why for _, heading in score.per_heading for why in heading.episode_reasons)
            for row, why in zip(rows, reasons, strict=True):
                row["reasons"] = list(why)
            result["noisy_panels"].append({"episodes": rows, **score.as_dict()})
    return json_safe_metrics(result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--controller", choices=[*REFERENCES, "zero", "poor"])
    source.add_argument("--checkpoint", type=Path)
    parser.add_argument("--panels", type=int, default=1)
    parser.add_argument("--seeds-per-panel", type=int, help="Change the sample size without changing the gate minimum")
    parser.add_argument("--seed", type=int, default=64000)
    args = parser.parse_args()
    if args.panels < 1:
        parser.error("--panels must be positive")
    if args.seeds_per_panel is not None and args.seeds_per_panel < 1:
        parser.error("--seeds-per-panel must be positive")
    if args.checkpoint:
        model, normalizer, path = load_sb3_checkpoint(
            str(args.checkpoint), None, lambda: build_env(MODEL, "hold"), plant_identity=current_plant_identity(MODEL)
        )
        try:

            def predict(obs):
                return model.predict(normalizer.normalize_obs(obs), deterministic=True)[0]

            report = run(predict, args.seed, args.panels, seeds_per_panel=args.seeds_per_panel)
            report.update(checkpoint=str(args.checkpoint), normalizer=str(path))
        finally:
            normalizer.close()
    else:
        report = run(args.controller, args.seed, args.panels, seeds_per_panel=args.seeds_per_panel)
        report.update(controller=args.controller)
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
