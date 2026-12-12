"""Reproduce one heading of the PR #728 zero-action reference. Simulation.

From a b69c4c04 checkout, run PYTHONPATH=. python /path/to/hold_reference.py
to repeat seeds 3042–3081 at yaw zero. Uses the PR's own hold thresholds,
floor truth and per-heading scorer. This is a single panel, not a certificate.
"""

import json
import statistics

from environments.shared.config import load_stage_config
from environments.shared.model_id import ModelId
from environments.shared.plant_contract import current_plant_identity
from environments.shared.reporting import stance_report as sr


def main():
    model = ModelId("triceratops_horridus", "robot")
    config = load_stage_config(model, 1)
    params = config["env_kwargs"]
    limits = sr.StanceV2Thresholds.from_curriculum(config["curriculum_kwargs"])
    dt = params["timestep"] * params["frame_skip"]
    panel = sr.run_panel(
        model,
        predict=sr._zero_action_predict(sr.model_env_class(model), params),
        episodes=limits.min_eval_episodes,
        seed=3042,
        settle_steps=limits.settle_steps,
        horizon=params["max_episode_steps"],
        env_kwargs=params,
        plant_identity=current_plant_identity(model),
        control_dt=dt,
        floor_truth=True,
        spawn_yaw=sr.SpawnYaw(0, whole_scene=True),
    )
    metrics = panel["stance_metrics"]
    verdict = sr.evaluate_stance_v2_gate(
        metrics, limits, horizon=params["max_episode_steps"], statue=None, control_dt=dt
    )
    results = {
        "heading_deg": 0,
        "first_seed": 3042,
        "reference": "zero-action",
        "episodes": len(metrics),
        "n_clean": verdict.n_clean,
        "passed_one_heading": verdict.passed,
        "clean_lcb": verdict.clean_lcb,
        "mean_reward": statistics.mean(m.reward for m in metrics),
        "max_settle_peak_floor_force_bw": max(m.settle_peak_floor_force_bw for m in metrics),
        "max_window_displacement_mm": 1000 * max(m.window_displacement_m for m in metrics),
        "min_foot_load_share": min(m.min_foot_load_share for m in metrics),
        "max_episode_yaw_change_deg": max(m.episode_yaw_change_deg for m in metrics),
        "min_all_feet_support": min(m.all_feet_support for m in metrics),
        "max_touchdown_rate": max(m.touchdown_rate for m in metrics),
        "failures": list(verdict.failures),
    }
    print(json.dumps(results, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
