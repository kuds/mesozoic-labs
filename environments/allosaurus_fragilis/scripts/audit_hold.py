"""Compare controls on one deterministic reset and disjoint noisy Hold panels.

Run with --controller balance --panels 3 for a scripted test of the active
Hold advancement rule. Checkpoints require their own frozen VecNormalize.
No selection or certification artifacts are written.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict
from pathlib import Path

import numpy as np

from environments.allosaurus_fragilis.scripts.reference_walk import ReferenceWalk, _smoothstep
from environments.shared.config import build_env, load_stage_config
from environments.shared.curriculum.manager import CurriculumManager, thresholds_from_configs
from environments.shared.curriculum.stance_gate import evaluate_stance_gate, stance_panel_from_episode_duties
from environments.shared.gait.constants import SATURATION_ABS
from environments.shared.gait.morphology import Morphology
from environments.shared.gait.recorder import SubstepContactRecorder
from environments.shared.model_id import ModelId
from environments.shared.plant_contract import current_plant_identity
from environments.shared.policy_loading import load_sb3_checkpoint
from environments.shared.stance_diagnostics import derive_stance_info

MODEL = ModelId("allosaurus_fragilis", "anatomical")


class AsymmetricBalance(ReferenceWalk):
    """Adversarial balance probe. Shift toward the right outer pad with both feet planted.

    Move the planned pressure centre only, keeping the foot targets fixed in
    the inverse dynamics solve. The 8 cm offset is inside digit IV's 14 cm
    lateral reach. The left foot keeps a small positive allocation so the
    controller still solves for its contact. No writes to state or sensors.
    """

    def _plan_balance(self):
        self._planning = True
        super()._plan_balance()
        self._planning = False

    def _foot_path(self, time):
        feet, shares, swing = super()._foot_path(time)
        transfer = _smoothstep((time - 0.5) / 3.0)[:, None]
        shares += 0.499 * transfer * np.array([1, -1])
        if self._planning:
            feet -= (0.08 * transfer)[:, :, None] * self.course[1]
        return feet, shares, swing


def _summarize(trace, steps, section):
    """Use touch minima for v1, direct substep contacts for floor loads."""
    rows = steps[section]
    if not rows:
        return None
    loads = trace.support_floor_mean[section].sum(axis=0)
    slip = trace.leg_slip_speed[section]
    slip = slip[np.isfinite(slip)]
    single = [row for row in rows if row["single_support_duty"]]
    return {
        "steps": len(rows),
        "return": float(trace.reward[section].sum()),
        "v1_unsupported": float(np.mean([derive_stance_info(row)["unsupported_duty"] for row in rows])),
        "reward_unsupported": float(np.mean([row["unsupported_duty"] for row in rows])),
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
        "max_motor_saturation_fraction": float((np.abs(trace.action[section]) >= SATURATION_ABS).mean(axis=0).max()),
        "max_drift_m": max(row["drift_distance"] for row in rows),
        "max_tilt_rad": max(row["tilt_angle"] for row in rows),
        "tail_yaw_range_deg": np.degrees(np.ptp(trace.joint_qpos[section, :2], axis=0)).tolist(),
    }


def episode(env, predictor, seed, settle_steps):
    """Select the controller only after reset so the reference sees the sampled pose."""
    obs, _ = env.reset(seed=seed)
    if predictor in ("walk", "balance", "asymmetric"):
        reference = AsymmetricBalance if predictor == "asymmetric" else ReferenceWalk
        controller = reference(env.model, env.data, walking=predictor == "walk")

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
        trace = recorder.end_episode()
    return {
        "seed": seed,
        "length": len(steps),
        "return": float(trace.reward.sum()),
        "terminated": terminated,
        "truncated": truncated,
        "reason": info.get("termination_reason"),
        "settle": _summarize(trace, steps, slice(None, settle_steps)),
        "steady": _summarize(trace, steps, slice(settle_steps, None)),
    }


def run(predictor, seed, panels):
    stage = load_stage_config(MODEL, "hold")
    manager = CurriculumManager(MODEL, thresholds_from_configs({1: stage}))
    thresholds = manager.current_threshold.stance_thresholds()
    horizon = stage["env_kwargs"]["max_episode_steps"]
    n = thresholds.min_eval_episodes
    with build_env(MODEL, "hold", reset_noise_scale=0.0) as clean:
        result = {
            "thresholds": asdict(thresholds),
            "horizon": horizon,
            "clean": episode(clean, predictor, seed, thresholds.settle_steps),
            "noisy_panels": [],
        }
    with build_env(MODEL, "hold") as env:
        for first in range(seed, seed + n * panels, n):
            rows = [episode(env, predictor, i, thresholds.settle_steps) for i in range(first, first + n)]
            lengths = [row["length"] for row in rows]
            returns = [row["return"] for row in rows]
            panel = stance_panel_from_episode_duties(
                episode_lengths=lengths,
                episode_duties=[row["steady"]["v1_unsupported"] if row["steady"] else None for row in rows],
                episode_rewards=returns,
                horizon=horizon,
            )
            passed, failures = evaluate_stance_gate(panel, thresholds)
            result["noisy_panels"].append(
                {
                    "episodes": rows,
                    "metrics": {k: v if math.isfinite(v) else None for k, v in asdict(panel).items()},
                    "passed": passed,
                    "failures": failures,
                    "would_advance": manager.should_advance(returns, lengths, stance_panel=panel),
                }
            )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--controller", choices=["balance", "walk", "zero", "poor", "asymmetric"])
    source.add_argument("--checkpoint", type=Path)
    parser.add_argument("--panels", type=int, default=1)
    parser.add_argument("--seed", type=int, default=64000)
    args = parser.parse_args()
    if args.panels < 1:
        parser.error("--panels must be positive")
    if args.checkpoint:
        model, normalizer, path = load_sb3_checkpoint(
            str(args.checkpoint), None, lambda: build_env(MODEL, "hold"), plant_identity=current_plant_identity(MODEL)
        )
        try:

            def predict(obs):
                return model.predict(normalizer.normalize_obs(obs), deterministic=True)[0]

            report = run(predict, args.seed, args.panels)
            report.update(checkpoint=str(args.checkpoint), normalizer=str(path))
        finally:
            normalizer.close()
    else:
        report = run(args.controller, args.seed, args.panels)
        report.update(controller=args.controller)
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
