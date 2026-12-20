"""Check the six-heading Hold report from synthetic floor traces on each configured plant."""

from __future__ import annotations

import csv
import json
from contextlib import closing
from dataclasses import replace
from itertools import product
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
import pytest
from scipy.special import betaincinv

from environments.shared import plant_contract
from environments.shared.config import load_stage_config
from environments.shared.gait.morphology import Morphology
from environments.shared.gait.quadruped_hold import episode_quadruped_hold
from environments.shared.gait.recorder import EpisodeTrace
from environments.shared.gait.stance_metrics import episode_stance_metrics
from environments.shared.model_id import ModelId
from environments.shared.reporting import save_results_csv, stance_report
from environments.shared.reporting.stage_artifacts import stance_heading_stage_result
from environments.shared.reporting.summaries import _canonical_stage_summary
from environments.shared.species_registry import env_class
from environments.shared.stage_manifest import load_stage_manifest

from .reporting_helpers import make_plant_identity
from .test_gait_stance_metrics import statue_trace

# Three seeds fail at yaw zero. One of them fails again at +90°. A fourth
# falls on the final step at -45°. Every heading passes, the grouped test fails.
_LIGHT = {(3042, 0), (3043, 0), (3044, 0), (3042, 90)}
_FALL = (3045, -45)


def _trace(body: Morphology, horizon: int, settle: int, share: float) -> EpisodeTrace:
    """One touchdown on the first scored step, then constant force on each foot."""
    feet, weight = body.n_feet, body.body_weight_n
    trace = statue_trace(horizon, n_feet=feet, dt=body.dt, frame_skip=body.frame_skip)
    # The first foot is up for the last two settling steps. The other feet
    # carry the balance of the weight. Earlier samples split it evenly.
    trace.leg_down_frac[settle - 2 : settle, 0] = 0
    trace.support_loaded_frac[settle - 2 : settle, 0] = 0
    trace.total_floor_mean[:] = trace.total_floor_max[:] = weight
    for loads in (
        trace.leg_floor_mean,
        trace.leg_floor_max,
        trace.leg_floor_min,
        trace.support_floor_mean,
        trace.touch,
    ):
        loads[:settle] = weight / feet
        loads[settle - 2 : settle, 0] = 0
        loads[settle - 2 : settle, 1:] = weight / (feet - 1)
        loads[settle:, 0] = weight * share
        loads[settle:, 1:] = weight * (1 - share) / (feet - 1)
    trace.reward[:] = 3
    return replace(trace, model_id=body.model_id, body_weight_n=weight)


def check_hold(model: ModelId, stage: str, tmp_path: Path) -> None:
    config = load_stage_config(model, stage)
    limits = config["curriculum_kwargs"]
    settle = limits["settle_steps"]
    minimum = limits["min_foot_load_share"]

    # Measure one real control interval independently of the report's clock.
    with closing(env_class(model)(**config["env_kwargs"])) as env:
        body = Morphology.from_env(env, model)
        horizon = env.max_episode_steps
        env.reset(seed=3042)
        start = env.data.time
        env.step(np.zeros(env.action_space.shape, dtype=np.float32))
        dt = env.data.time - start

    good = _trace(body, horizon, settle, minimum + 0.01)
    light = _trace(body, horizon, settle, minimum - 0.01)
    fall = replace(good, terminated=True, truncated=True, termination_reason="fall", reward=good.reward.copy())
    fall.reward[-1] -= 400
    traces = {"good": good, "light": light, "fall": fall}
    measured = {name: episode_stance_metrics(raw, settle_steps=settle) for name, raw in traces.items()}
    diagnostics = {name: episode_quadruped_hold(raw, settle_steps=settle) for name, raw in traces.items()}

    def replay(_env: Any, *, spawn_yaw: stance_report.SpawnYaw, settle_steps: int, **panel: Any) -> None:
        # Reuse measurements of identical traces instead of simulating 240 episodes.
        assert settle_steps == settle
        for index in range(panel["episodes"]):
            key = (panel["seed"] + index, spawn_yaw.yaw_deg)
            name = "fall" if key == _FALL else "light" if key in _LIGHT else "good"
            raw = traces[name]
            panel["stance_metrics"].append(measured[name])
            panel["quadruped_hold"].append(diagnostics[name])
            panel["lengths"].append(raw.length)
            panel["terminated_flags"].append(raw.terminated)
            panel["rewards"].append(sum(raw.reward))
            panel["duties"].append(0.0)
            panel["bilateral_duties"].append(1.0)
            panel["single_duties"].append(0.0)

    # Synthetic inputs have no checkpoint to authenticate. Keep the production
    # environments, panel reductions, six-heading judge and all report writers.
    identity = make_plant_identity(**model.record(), model_path=model.asset_path(Path("environments")).as_posix())
    with (
        patch.object(plant_contract, "current_plant_identity", return_value=identity),
        patch.object(plant_contract, "validate_environment_plant"),
        patch.object(stance_report, "_roll_episodes", replay),
    ):
        report = stance_report.build_stance_heading_report(
            model, stage, stage_config=config, zero_action=True, seed=3042
        )

    paths = stance_report.write_stance_heading_report(tmp_path, report)
    saved = json.loads(paths["stance_heading_report_json"].read_text(encoding="utf-8"))
    assert saved["passed"] is False
    assert all(cell["result"]["passed"] for cell in saved["headings"])
    assert saved["result"]["pooled_episodes"]["n_clean"] == 235
    # Independent beta quantiles for the exact one-sided bounds.
    bound = float(betaincinv(36, 5, 0.05))
    assert bound < limits["min_clean_hold_lcb"] < betaincinv(37, 4, 0.05)
    expected = {
        "stance_required_seeds": 40,
        "stance_observed_seeds": 40,
        "stance_heading_count": 6,
        "stance_policy_episodes": 240,
        "stance_heading_clean_seeds": 36,
        "stance_heading_clean_seed_fraction": 0.9,
        "stance_heading_clean_seed_lcb": bound,
    }
    reference = load_stage_manifest(model).by_id(stage).reference
    result = {
        "stage": reference,
        "timesteps": 0,
        "gate_kind": saved["scored_gate_kind"],
        "publication_gate_passed": saved["passed"],
        **stance_heading_stage_result(saved),
    }
    summary = _canonical_stage_summary(result)
    path = save_results_csv([result], {reference: config}, model, "PPO", 42, tmp_path)
    with path.open(newline="", encoding="utf-8") as handle:
        (export,) = csv.DictReader(handle)
    assert summary["stage_passed"] is False and export["stage_passed"] == "False"
    for field, value in expected.items():
        assert result[field] == pytest.approx(value, abs=1e-12)
        assert summary[field] == float(export[field]) == round(value, 4)

    assert saved["control_dt"] == saved["measurement"]["dt"] == pytest.approx(dt)
    assert len(saved["measurement"]["feet"]) == body.n_feet
    assert saved["horizon"] == horizon == 1000
    rate = 1 / (body.n_feet * (horizon - settle) * dt)
    with paths["stance_heading_panel_csv"].open(newline="", encoding="utf-8") as handle:
        rows = [row for row in csv.DictReader(handle) if row["role"] == "policy"]
    assert len(rows) == 240
    cells = {(int(row["panel_seed"]), float(row["yaw_deg"])): row for row in rows}
    assert cells.keys() == set(product(range(3042, 3082), (-90, -45, 0, 45, 90, 180)))
    for key, row in cells.items():
        assert int(row["length"]) == horizon
        assert int(row["support_window_start_step"]) == settle
        assert float(row["touch_min_window_s"]) == pytest.approx(dt)
        assert float(row["control_dt"]) == pytest.approx(dt)
        assert float(row["touchdown_rate"]) == pytest.approx(rate)
        expected_share = minimum + (-0.01 if key in _LIGHT else 0.01)
        assert float(row["min_foot_load_share"]) == pytest.approx(expected_share)
        if body.is_quadruped:
            # Each synthetic trace keeps the same load split after settling.
            assert float(row["foot_load_share_sliding_min"]) == pytest.approx(expected_share)
            assert row["lightest_foot_sliding"] == "fr"
        else:
            assert "foot_load_share_sliding_min" not in row
        assert float(row["reward"]) == (2600 if key == _FALL else 3000)
        assert row["terminated"] == str(key == _FALL)
        assert row["reached_horizon"] == str(key != _FALL)
        assert row["clean"] == str(key not in _LIGHT and key != _FALL)
        if key in _LIGHT:
            assert "min_foot_load_share:" in row["reasons"]
        if key == _FALL:
            assert "horizon:" in row["reasons"]

    text = " ".join(paths["stance_heading_report_txt"].read_text(encoding="utf-8").split())
    assert f"seeds clean at every heading 36 / 40 LCB95 {bound:.4f}" in text
    assert "episodes clean, pooled 235 / 240" in text
    assert "GATE: FAIL" in text
    compact = " ".join(stance_report.render_hold_summary(saved).split())
    assert "Clean seeds at every heading 36/40 Headings passed 6/6" in compact
    assert f"Lowest foot load share {minimum - 0.01:.2%} required ≥ {minimum:.2%}" in compact
    assert f"over {dt:g} s. Duty starts after {settle} steps." in compact
    assert "+0 37/40 0.8174 1.0000 3000.0 PASS" in compact
    assert "-45 39/40 0.8868 0.9750 2990.0 PASS" in compact
