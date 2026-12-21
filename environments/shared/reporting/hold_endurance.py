"""Long Hold replay for the selected policy and zero action. Never used for selection or certification."""

from __future__ import annotations

import logging
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from ..action_statistics import OSCILLATION_FIELDS
from ..constants import PUBLICATION_SEED_START
from ..curriculum.stance_gate_v2 import StanceV2Thresholds
from ..curriculum.stance_heading_gate import HEADING_GRID_DEG, STANCE_HEADING_GATE_KIND
from ..file_io import atomic_write_json, atomic_write_text
from ..gait.events import steps_for
from ..hold_timing import ENDURANCE_SECONDS, ENDURANCE_SETTLE_SECONDS
from ..model_id import ModelId
from ..run_layout import StageLayout
from .formatting import json_safe_metrics

logger = logging.getLogger(__name__)
ENDURANCE_STEM = "hold_gate_probe_endurance"


def endurance_rows(
    model_id: ModelId,
    stage_config: dict[str, Any],
    predict: Any,
    *,
    seed: int,
    episodes: int,
    headings: Sequence[float] = HEADING_GRID_DEG,
    plant_identity: Any = None,
) -> list[dict[str, Any]]:
    """Pair selected and zero-action trials. Experimental rollouts may use an unregistered control rate."""
    from . import stance_report as stance

    if episodes < 1 or not headings:
        raise ValueError("Hold endurance needs at least one reset seed and one heading")
    thresholds = StanceV2Thresholds.from_curriculum(stage_config["curriculum_kwargs"])
    limit = thresholds.max_window_displacement_m
    cls = stance.model_env_class(model_id)
    kwargs = dict(stage_config["env_kwargs"])
    env = cls(**kwargs)
    try:
        dt = float(env.dt)
        refusals = stance.heading_protocol_refusals(kwargs, env.unwrapped.model)
        if refusals:
            raise ValueError(", ".join(refusals))
    finally:
        env.close()
    horizon = steps_for(ENDURANCE_SECONDS, dt)
    settle = steps_for(ENDURANCE_SETTLE_SECONDS, dt)
    # Change only the time limit. The physical model, reward, and command mapping stay as trained.
    kwargs["max_episode_steps"] = horizon
    zero = stance._zero_action_predict(cls, kwargs)
    rows = []
    for yaw in headings:
        for role, controller in (("policy", predict), ("zero_action", zero)):
            panel = stance.run_panel(
                model_id,
                predict=controller,
                episodes=episodes,
                seed=seed,
                settle_steps=settle,
                horizon=horizon,
                env_kwargs=kwargs,
                plant_identity=plant_identity,
                control_dt=dt,
                floor_truth=True,
                spawn_yaw=stance.SpawnYaw(yaw, whole_scene=True),
            )
            for episode, metrics in zip(panel["episodes"], panel["stance_metrics"], strict=True):
                diagnostics = episode.get("biped_hold") or episode.get("quadruped_hold") or {}
                drift = metrics.window_displacement_m
                rows.append(
                    {
                        "role": role,
                        "yaw_deg": yaw,
                        "seed": episode["seed"],
                        "control_dt": dt,
                        "length": metrics.length,
                        "reward": metrics.reward,
                        "reached_horizon": bool(episode["reached_horizon"]),
                        "window_displacement_m": drift,
                        "over_drift_limit": bool(drift > limit) if math.isfinite(drift) else None,
                        "all_feet_support": metrics.all_feet_support,
                        **{key: diagnostics.get(key) for key in OSCILLATION_FIELDS},
                    }
                )
    return rows


def measure_hold_endurance(
    model_id: ModelId,
    stage_config: dict[str, Any],
    model_path: str,
    vecnorm_path: str,
    *,
    seed: int = PUBLICATION_SEED_START,
    episodes: int = 2,
) -> dict[str, Any]:
    """Replay the same reset seeds at every heading with a common physical observation window."""
    from ..plant_contract import current_plant_identity
    from ..task_fingerprint import stage_task_fingerprint
    from . import stance_report as stance

    identity = current_plant_identity(model_id)
    task = stage_task_fingerprint(model_id, "hold", stage_config=stage_config, plant_identity=identity)
    cls = stance.model_env_class(model_id)
    predict, _ = stance._load_policy(
        model_path, vecnorm_path, lambda: cls(**stage_config["env_kwargs"]), plant_identity=identity
    )
    rows = endurance_rows(model_id, stage_config, predict, seed=seed, episodes=episodes, plant_identity=identity)
    dt = rows[0]["control_dt"]
    return {
        "schema": "hold_endurance/v1",
        "diagnostic_only": True,
        **model_id.record(),
        "task_sha256": task["task_sha256"],
        "reset_seeds": list(range(seed, seed + episodes)),
        "handoff": stance._panel_handoff(model_path, vecnorm_path, zero_action=False),
        "control_dt": dt,
        "horizon": steps_for(ENDURANCE_SECONDS, dt),
        "settle_steps": steps_for(ENDURANCE_SETTLE_SECONDS, dt),
        "max_window_displacement_m": stage_config["curriculum_kwargs"]["max_window_displacement_m"],
        "episodes": json_safe_metrics(rows),
    }


def render_hold_endurance(report: dict[str, Any]) -> str:
    """Summarise full trials separately from drift, including excursions before an early stop."""
    from .hold_requirements import format_hold_metric

    rows = report["episodes"]
    limit_m = report["max_window_displacement_m"]
    limit = f"{limit_m:g} m" if limit_m >= 1 else format_hold_metric("max_window_displacement_m", limit_m)
    lines = []
    for role, label in (("policy", "Selected"), ("zero_action", "Zero action")):
        trials = [row for row in rows if row["role"] == role]
        full = sum(row["reached_horizon"] for row in trials)
        measured = [row for row in trials if row["over_drift_limit"] is not None]
        over = [row for row in measured if row["over_drift_limit"]]
        headings = ", ".join(f"{yaw:g}°" for yaw in sorted({row["yaw_deg"] for row in over if "yaw_deg" in row}))
        detail = ""
        if trials and "timestep_s" in trials[0]:
            if all("is_success" in r for r in trials):
                detail = f", {sum(r['is_success'] for r in trials)} within all limits"
            if faults := sum(bool(r.get("physics_failure")) for r in trials):
                detail += f", {faults} physics faults"
            headings = ", ".join(f"{dt * 1000:g} ms" for dt in sorted({r["timestep_s"] for r in over}))
        drift = f"drift {len(over)}/{len(measured)} over {limit}" if measured else "drift unavailable"
        lines.append(f"{label} {full}/{len(trials)} full{detail}, {drift}" + (f" at {headings}" if headings else ""))
    duration = report["horizon"] * report["control_dt"]
    settle = report["settle_steps"] * report["control_dt"]
    return f"{duration:g} s Hold diagnostic including {settle:g} s settling. " + " · ".join(lines) + ".\n"


def publish_hold_endurance(
    model_id: ModelId,
    stage_config: dict[str, Any],
    stage_dir: Path,
    model_dir: Path,
    report: dict[str, Any] | None,
) -> None:
    """Only full publication panels incur the extra trials. Rejudging retires stale probes."""
    curriculum = stage_config.get("curriculum_kwargs", {})
    if curriculum.get("gate_kind") != STANCE_HEADING_GATE_KIND or model_id.embodiment != "anatomical":
        return
    try:
        from ..config import read_recorded_stage_config
        from ..curriculum.checkpoints import select_handoff_checkpoint

        target = StageLayout(stage_dir).evaluation / ENDURANCE_STEM
        target.with_suffix(".txt").unlink(missing_ok=True)
        target.with_suffix(".json").unlink(missing_ok=True)
        if not report or report.get("episodes", 0) < curriculum["min_eval_episodes"]:
            return
        handoff = select_handoff_checkpoint(model_dir)
        if handoff is None:
            raise ValueError("missing selected checkpoint and normalization pair")
        _, stem, stats = handoff
        probe = measure_hold_endurance(model_id, stage_config, f"{stem}.zip", stats)
        config = read_recorded_stage_config(stage_dir) or {}
        probe["training_seed"] = config.get("run", {}).get("seed")
        if probe["handoff"] != report["handoff"]:
            raise ValueError("endurance and Hold panel checkpoints differ")
        summary = render_hold_endurance(probe)
        atomic_write_json(target.with_suffix(".json"), probe, allow_nan=False)
        atomic_write_text(target.with_suffix(".txt"), summary)
        logger.info("%s", summary.strip())
    except Exception:
        logger.warning("Hold endurance diagnostic unavailable for %s", model_id, exc_info=True)
