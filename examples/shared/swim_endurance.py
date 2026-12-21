"""Paired, post-selection Hold diagnostic on the two swimmer physics clocks."""

import hashlib
from itertools import product
from pathlib import Path

import numpy as np

from environments.shared.file_io import atomic_write_json, atomic_write_text, read_json_object
from environments.shared.hold_timing import ENDURANCE_SECONDS, ENDURANCE_SETTLE_SECONDS, SWIM_TIMESTEPS_S
from environments.shared.reporting.hold_endurance import ENDURANCE_STEM, render_hold_endurance

from .swim_saturation import oscillation_metrics
from .swim_screen import DECISION_S, limits


def _trial(env, predict, seed, settle, limit):
    obs, _ = env.reset(seed=seed)
    actions = []
    start = end = None
    total = 0.0
    for _ in range(env.max_steps):
        action = predict(obs) if predict else np.zeros(env.action_space.shape, dtype=np.float32)
        obs, reward, terminated, truncated, info = env.step(action)
        total += reward
        if not info["physics_failure"]:
            actions.append(action)
            # A fault can leave invalid coordinates in data. Retain only completed decisions.
            if env.steps == settle:
                start = env.mantle.subtree_com[:2].copy()
            elif env.steps > settle:
                end = env.mantle.subtree_com[:2].copy()
        if terminated or truncated:
            break
    else:
        raise RuntimeError("Hold endurance did not end at the configured horizon")
    drift = float(np.linalg.norm(end - start)) if start is not None and end is not None else None
    return {
        "role": "policy" if predict else "zero_action",
        "seed": seed,
        "control_dt": env.decision_dt,
        "timestep_s": float(env.model.opt.timestep),
        "length": len(actions),
        "reward": total,
        "reached_horizon": len(actions) == env.max_steps and not terminated,
        "window_displacement_m": drift,
        "over_drift_limit": drift > limit if drift is not None else None,
        **oscillation_metrics(actions, len(actions), settle_s=ENDURANCE_SETTLE_SECONDS),
        **{
            k: info[k]
            for k in (
                "physics_failure",
                "peak_drift_m",
                "peak_vertical_m",
                "peak_tilt_deg",
                "is_success",
                "first_failure",
                "first_failure_s",
            )
        },
    }


def measure_endurance(task, predict, seeds):
    """Replay the primary starts. Preserve separate native depth, tilt and spawn-drift outcomes."""
    seeds = list(seeds)
    limit = limits(task.species).drift
    settle = round(ENDURANCE_SETTLE_SECONDS / DECISION_S)
    rows = []
    for timestep in SWIM_TIMESTEPS_S:
        with task.factory(timestep_s=timestep, endurance=True) as env:
            for seed in seeds:
                for controller in (predict, None):
                    rows.append(_trial(env, controller, seed, settle, limit))
    return dict(
        schema="hold_endurance/v1",
        diagnostic_only=True,
        species=task.species,
        behavior=task.behavior,
        reset_seeds=seeds,
        control_dt=DECISION_S,
        horizon=round(ENDURANCE_SECONDS / DECISION_S),
        settle_steps=settle,
        max_window_displacement_m=limit,
        episodes=rows,
    )


def endurance_line(roots: list[Path], summary: dict) -> str:
    """Only show a saved probe for the selected bytes, evaluated plant and complete start panel."""
    selected = summary.get("selected")
    if summary.get("behavior") != "hold" or not selected:
        return ""
    seeds = map(int, selected["seeds"].split())
    expected = set(product(seeds, SWIM_TIMESTEPS_S, ("policy", "zero_action")))
    for root in roots:
        probe = read_json_object(root / "reports" / f"{ENDURANCE_STEM}.json")
        if not probe or probe.get("schema") != "hold_endurance/v1":
            continue
        if any(probe.get(k) != summary[k] for k in ("species", "behavior")) or any(
            probe.get(k) != selected[k] for k in ("plant_sha256", "checkpoint_sha256")
        ):
            continue
        rows = probe["episodes"]
        if len(rows) == len(expected) and {(r["seed"], r["timestep_s"], r["role"]) for r in rows} == expected:
            return "\n" + render_hold_endurance(probe)
    return ""


def publish_endurance(root: Path, task, selected, seeds, *, allow_plant_change: bool):
    """Use the already selected bytes. Never add an endurance trial to the ranking panel."""
    from .train_marine import _load_policy

    archive = Path(selected["checkpoint"]).read_bytes()
    if hashlib.sha256(archive).hexdigest() != selected["checkpoint_sha256"]:
        raise ValueError("Checkpoint changed since screening")
    model = _load_policy(archive, task, allow_plant_change=allow_plant_change)
    result = measure_endurance(task, lambda obs: model.predict(obs, deterministic=True)[0], seeds)
    settings = read_json_object(root / "settings.json") or {}
    result.update(
        checkpoint_sha256=selected["checkpoint_sha256"],
        plant_sha256=selected["plant_sha256"],
        training_seed=settings.get("seed") if settings.get("requested_decisions") else None,
    )
    target = root / "reports" / ENDURANCE_STEM
    atomic_write_json(target.with_suffix(".json"), result, allow_nan=False)
    line = render_hold_endurance(result)
    atomic_write_text(target.with_suffix(".txt"), line)
    # Selection has already produced the report. Append the diagnostic without rerunning the screens.
    summary = target.parent / "summary.md"
    if summary.is_file():
        atomic_write_text(summary, summary.read_text(encoding="utf-8") + "\n" + line)
