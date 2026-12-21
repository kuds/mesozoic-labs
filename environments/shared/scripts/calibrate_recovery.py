"""Measure quiet Hold posture for a land model with a Recover stage.

Use --hold-stage-dir with a trusted, certified Hold stage from the same
model. The two Compsognathus models retain their fixed-command protocol
and take no Hold input. Neither protocol certifies a recovery policy.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import inspect
import json
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from functools import partial
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

from environments.shared.config import load_stage_config
from environments.shared.curriculum.recovery_gate import binomial_lcb, binomial_ucb
from environments.shared.episode_outcome import survived_horizon
from environments.shared.file_io import atomic_write_json, sha256_hex
from environments.shared.gait.events import steps_for
from environments.shared.model_id import EMBODIMENTS, ModelId
from environments.shared.paths import REPOSITORY_ROOT as REPO_ROOT
from environments.shared.perturbation import derive_push_parameters, home_floor_contacts
from environments.shared.recovery_evaluation import (
    constant_action_controller,
    posture_sample,
    quiet_posture_thresholds,
    roll_recovery_panel,
    safe_posture,
)
from environments.shared.species_names import model_entry, model_ids
from environments.shared.species_registry import env_class, get_species_config
from environments.shared.stage_manifest import load_stage_manifest

QUIET_SEED = 1042
SELECTION_SEED = 2042
HELDOUT_SEED = 7042
STRESS_SEED = 8042
QUIET_SETTLE_S = 1.0
MULTIPLES = (0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
FLOORS = {"height_error_max_m": 0.005, "tilt_max_rad": 0.08, "planar_speed_max_mps": 0.08}


def _recovery_models() -> tuple[ModelId, ...]:
    """Every manifest model whose stage manifest declares a ``recover`` stage."""
    return tuple(
        model_id
        for model_id in model_ids()
        if any(entry.id == "recover" for entry in load_stage_manifest(model_id).stages)
    )


def _source_paths(model_id: ModelId) -> list[str]:
    """The repository files the calibration depends on, recorded with their digests.

    This script, the model's environment modules (the embodiment's class and
    its bases inside ``environments/<species>/``), the shared base environment,
    perturbation and recover-gate judge, the model's MJCF and its stage configs.
    """
    env_modules = [
        Path(inspect.getsourcefile(cls) or "").resolve().relative_to(REPO_ROOT).as_posix()
        for cls in env_class(model_id).__mro__
        if cls.__module__.startswith(f"environments.{model_id.species}.")
    ]
    manifest = load_stage_manifest(model_id)
    return [
        "environments/shared/scripts/calibrate_recovery.py",
        *env_modules,
        "environments/shared/base_env.py",
        "environments/shared/perturbation.py",
        "environments/shared/episode_outcome.py",
        "environments/shared/gait/events.py",
        "environments/shared/recovery_evaluation.py",
        "environments/shared/curriculum/recovery_gate.py",
        str(model_entry(model_id)["model_path"]),
        *(
            (model_id.path(Path("configs")) / manifest.resolve(stage).config_file).as_posix()
            for stage in ("hold", "recover")
        ),
    ]


def certified_hold_measurement(model_id: ModelId, stage_dir: Path) -> dict[str, Any]:
    """Collect the verified Hold reference and record its model-specific sources."""
    from environments.shared.recovery_hold import measure_hold_reference

    measurement = measure_hold_reference(stage_dir, model_id=model_id)
    paths = [*_source_paths(model_id), "environments/shared/recovery_hold.py"]
    measurement["provenance"] = {"source_sha256": {path: sha256_hex(REPO_ROOT / path) for path in paths}}
    return measurement


class TracedEnv:
    """Keep physical per-step measurements while the shared judge rolls episodes."""

    def __init__(self, env: Any):
        self.env = env
        self.traces: list[list[list[float]]] = []

    def __getattr__(self, name: str) -> Any:
        return getattr(self.env, name)

    def reset(self, **kwargs: Any) -> Any:
        self.traces.append([])
        return self.env.reset(**kwargs)

    def step(self, action: np.ndarray) -> Any:
        result = self.env.step(action)
        self.traces[-1].append(posture_sample(self.env))
        return result


def _new_env(model_id: ModelId, multiple: float, interval: float | None = None) -> Any:
    kwargs = dict(load_stage_config(model_id, "recover")["env_kwargs"])
    kwargs["perturbation_capture_velocity_multiple"] = multiple
    if interval is not None:
        kwargs["perturbation_interval"] = interval
    return get_species_config(model_id).env_class(**kwargs)


def _brace(env: Any) -> np.ndarray:
    """Predeclared small symmetric hip/ankle bias; never fitted to pushed panels."""
    action = np.zeros(env.model.nu, dtype=np.float64)
    for index in range(env.model.nu):
        name = env.model.actuator(index).name
        if "hip_pitch" in name:
            action[index] = 0.005
        elif "ankle_act" in name:
            action[index] = -0.005
    return action


def _safe_mask(trace: np.ndarray, safe: dict[str, float], reference: float) -> np.ndarray:
    return np.fromiter((safe_posture(row, safe, reference) for row in trace), dtype=bool, count=len(trace))


def _geometry(env: Any) -> dict[str, Any]:
    data = mujoco.MjData(env.model)
    mujoco.mj_resetDataKeyframe(env.model, data, env._reset_keyframe_id)
    mujoco.mj_forward(env.model, data)
    params = derive_push_parameters(
        env.model, capture_velocity_multiple=1.0, duration_s=0.2, keyframe_id=env._reset_keyframe_id
    )
    root_body_id = int(params["root_body_id"])
    contacts = home_floor_contacts(env.model, data, root_body_id)
    push_body_id = int(params.get("push_body_id", root_body_id))
    return {
        "home_subtree_com_xyz_m": data.subtree_com[root_body_id].tolist(),
        "home_root_body_com_xyz_m": data.xipos[root_body_id].tolist(),
        "home_floor_contact_xy_m": contacts.tolist(),
        "home_contact_aabb_xy_min_m": contacts.min(axis=0).tolist(),
        "home_contact_aabb_xy_max_m": contacts.max(axis=0).tolist(),
        "root_body_name": env.model.body(root_body_id).name,
        "root_body_mass_kg": float(env.model.body_mass[root_body_id]),
        "push_body_name": env.model.body(push_body_id).name,
        "push_body_mass_kg": float(env.model.body_mass[push_body_id]),
        "home_push_body_com_xyz_m": data.xipos[push_body_id].tolist(),
    }


def _quiet(model_id: ModelId, episodes: int) -> dict[str, Any]:
    env = _new_env(model_id, 0.0)
    settle_steps = steps_for(QUIET_SETTLE_S, env.dt)
    dwell_steps = load_stage_config(model_id, "recover")["curriculum_kwargs"]["recovery_dwell_steps"]
    traces = []
    lengths = []
    try:
        action = np.zeros(env.model.nu)
        for seed in range(QUIET_SEED, QUIET_SEED + episodes):
            env.reset(seed=seed)
            trace = []
            while True:
                _, _, terminated, truncated, _ = env.step(action)
                trace.append(posture_sample(env))
                if terminated or truncated:
                    break
            if not survived_horizon(len(trace), env.max_episode_steps, terminated=terminated):
                raise RuntimeError(f"{model_id}: quiet zero-command null did not survive every calibration episode")
            traces.append(np.asarray(trace))
            lengths.append(len(trace))
        samples = np.concatenate([trace[settle_steps:] for trace in traces])
        reference, p999, safe = quiet_posture_thresholds(samples, floors=FLOORS)
        episode_rows = []
        for index, episode_trace in enumerate(traces):
            mask = _safe_mask(episode_trace, safe, reference)
            unsafe = np.flatnonzero(~mask)
            first_dwell = next(
                (step for step in range(len(mask) - dwell_steps + 1) if np.all(mask[step : step + dwell_steps])),
                None,
            )
            episode_rows.append(
                {
                    "seed": QUIET_SEED + index,
                    "length": lengths[index],
                    "first_safe_dwell_start_s": None if first_dwell is None else (first_dwell + 1) * env.dt,
                    "last_unsafe_state_time_s": None if not len(unsafe) else (int(unsafe[-1]) + 1) * env.dt,
                    "postsettle_safe_fraction": float(np.mean(mask[settle_steps:])),
                }
            )
        return {
            "source_controller": "zero_command_position_pd_not_certified_stance",
            "calibration_seeds": [QUIET_SEED, QUIET_SEED + episodes - 1],
            "postsettle_steps_per_episode": env.max_episode_steps - settle_steps,
            "postsettle_samples": len(samples),
            "settle_steps": settle_steps,
            "settle_seconds": settle_steps * env.dt,
            "height_reference_m": reference,
            "quiet_p99_9": p999,
            "engineering_floors": FLOORS,
            "threshold_rule": "ceil(1e6 * max(engineering_floor, 1.5 * quiet_p99.9)) / 1e6",
            "safe_set": safe,
            "min_foot_force_p0_1_n": float(np.quantile(samples[:, 3], 0.001)),
            "episodes": episode_rows,
            "brace_action": _brace(env).tolist(),
            "actuator_names": [env.model.actuator(i).name for i in range(env.model.nu)],
            "plant_geometry": _geometry(env),
        }
    finally:
        env.close()


def _quiet_brace(model_id: ModelId, calibration: dict[str, Any], episodes: int) -> dict[str, Any]:
    env = _new_env(model_id, 0.0)
    settle_steps = calibration["settle_steps"]
    rows = []
    try:
        for seed in range(QUIET_SEED, QUIET_SEED + episodes):
            env.reset(seed=seed)
            trace = []
            while True:
                _, _, terminated, truncated, _ = env.step(_brace(env))
                trace.append(posture_sample(env))
                if terminated or truncated:
                    break
            mask = _safe_mask(np.asarray(trace), calibration["safe_set"], calibration["height_reference_m"])
            rows.append(
                {
                    "seed": seed,
                    "length": len(trace),
                    "terminated": bool(terminated),
                    "truncated": bool(truncated),
                    "full_horizon": survived_horizon(len(trace), env.max_episode_steps, terminated=terminated),
                    "postsettle_safe_fraction": float(np.mean(mask[settle_steps:]))
                    if len(mask) > settle_steps
                    else 0.0,
                }
            )
        return {"controller_id": "fixed_brace_pd", "episodes": rows}
    finally:
        env.close()


def _panel(
    model_id: ModelId,
    calibration: dict[str, Any],
    *,
    multiple: float,
    episodes: int,
    seed: int,
    brace: bool = False,
    interval: float | None = None,
) -> dict[str, Any]:
    curriculum = load_stage_config(model_id, "recover")["curriculum_kwargs"]
    recover_steps = curriculum["recovery_t_recover_steps"]
    dwell_steps = curriculum["recovery_dwell_steps"]
    env = _new_env(model_id, multiple, interval)
    traced = TracedEnv(env)
    try:
        action = _brace(env) if brace else np.zeros(env.model.nu)
        evidence = roll_recovery_panel(
            traced,
            constant_action_controller(action.tolist()),
            controller_id="fixed_brace_pd" if brace else "zero_command_pd",
            episodes=episodes,
            seed=seed,
            t_recover_steps=recover_steps,
            dwell_steps=dwell_steps,
            safe_set=calibration["safe_set"],
            height_reference=calibration["height_reference_m"],
        )
        successes = sum(row.success for row in evidence.episodes)
        full = sum(row.full_horizon for row in evidence.episodes)
        recovered = sum(row.recovered for row in evidence.shoves)
        reentry = [(row.recovery_step - row.end_step) * env.dt for row in evidence.shoves if row.recovered]
        rows = []
        for row in evidence.shoves:
            trace = np.asarray(traced.traces[row.episode - 1])
            response = trace[row.start_step : min(len(trace), row.end_step + recover_steps + dwell_steps)]
            rows.append(
                {
                    **asdict(row),
                    "reentry_delay_s": (row.recovery_step - row.end_step) * env.dt if row.recovered else None,
                    "response_peak_height_error_m": float(
                        np.max(np.abs(response[:, 0] - calibration["height_reference_m"]))
                    ),
                    "response_peak_tilt_rad": float(np.max(response[:, 1])),
                    "response_peak_planar_speed_mps": float(np.max(response[:, 2])),
                }
            )
        manifest = env.perturbation_manifest()
        return {
            "controller_id": evidence.controller_id,
            "action": action.tolist(),
            "seeds": [seed, seed + episodes - 1],
            "perturbation": manifest,
            "discrete_timing": {
                "control_dt_s": env.dt,
                "duration_steps": env._push_duration_steps,
                "actual_duration_s": env._push_duration_steps * env.dt,
                "actual_impulse_ns": env._push_force_n * env._push_duration_steps * env.dt,
                "interval_steps": env._push_interval_steps,
                "jitter_steps": env._push_jitter_steps,
                "minimum_start_spacing_s": (env._push_interval_steps - 2 * env._push_jitter_steps) * env.dt,
                "reentry_deadline_steps": recover_steps,
                "dwell_steps": dwell_steps,
            },
            "summary": {
                "episodes": episodes,
                "episode_successes": successes,
                "episode_success_fraction": successes / episodes,
                "episode_success_lcb95": binomial_lcb(successes, episodes),
                "episode_success_ucb95": binomial_ucb(successes, episodes),
                "full_horizon_episodes": full,
                "full_horizon_fraction": full / episodes,
                "mean_episode_length": float(np.mean([row.length for row in evidence.episodes])),
                "judged_shoves": len(evidence.shoves),
                "recovered_shoves": recovered,
                "recovered_shove_fraction": recovered / len(evidence.shoves) if evidence.shoves else None,
                "recovered_reentry_delay_p50_s": float(np.median(reentry)) if reentry else None,
                "recovered_reentry_delay_p95_s": float(np.quantile(reentry, 0.95)) if reentry else None,
                "recovered_reentry_delay_max_s": max(reentry) if reentry else None,
            },
            "episodes": [asdict(row) for row in evidence.episodes],
            "shoves": rows,
        }
    finally:
        env.close()


def _run_model(arguments: tuple[ModelId, int, int, int, int, str | None]) -> dict[str, Any]:
    model_id, quiet_episodes, screen_episodes, heldout_episodes, screen_workers, checkpoint_dir = arguments
    calibration = _quiet(model_id, quiet_episodes)
    print(f"QUIET {model_id}: {json.dumps(calibration['safe_set'])}", flush=True)
    screens: list[dict[str, Any]] = []

    def checkpoint(extra: dict[str, Any] | None = None) -> None:
        if checkpoint_dir is not None:
            path = Path(checkpoint_dir) / f"{model_id.species}_{model_id.embodiment}.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            values = {**model_id.record(), "quiet_calibration": calibration, "selection_panels": screens}
            values.update(extra or {})
            path.write_text(json.dumps(values, separators=(",", ":"), allow_nan=False) + "\n", encoding="utf-8")

    # Independent force levels can use a bounded worker pool. Sorting the
    # returned panels preserves the same selection with any worker count.
    with ProcessPoolExecutor(max_workers=screen_workers) as pool:
        screen = partial(_screen_panel, model_id, calibration, screen_episodes)
        for panel in pool.map(screen, MULTIPLES):
            screens.append(panel)
            checkpoint()
            print(
                f"SCREEN {model_id} {panel['perturbation']['capture_velocity_multiple']:g}: "
                f"{json.dumps(panel['summary'])}",
                flush=True,
            )
        # Refine sharp transitions on selection seeds only. First use four
        # interior points; if that still misses the admissible survival
        # bracket, refine the crossing once more at fivefold resolution.
        for refinement in range(2):
            if refinement and _candidates(screens):
                break
            brackets = [
                (lower, upper)
                for lower, upper in zip(screens, screens[1:])
                if lower["summary"]["episode_success_fraction"] > 0.5
                and upper["summary"]["episode_success_fraction"] <= 0.5
            ]
            if not brackets:
                break
            lower, upper = brackets[0]
            multiples = np.linspace(
                lower["perturbation"]["capture_velocity_multiple"],
                upper["perturbation"]["capture_velocity_multiple"],
                6,
            )[1:-1]
            for panel in pool.map(screen, multiples.tolist()):
                screens.append(panel)
                checkpoint()
                print(
                    f"REFINE {model_id} {panel['perturbation']['capture_velocity_multiple']:g}: "
                    f"{json.dumps(panel['summary'])}",
                    flush=True,
                )
            screens.sort(key=lambda panel: panel["perturbation"]["capture_velocity_multiple"])
        candidates = _candidates(screens)
        if not candidates:
            raise RuntimeError(f"{model_id}: no screened multiple meets selection rule; expand/reconsider sweep")
        selected = candidates[0]["perturbation"]["capture_velocity_multiple"]
        print(f"SELECTED {model_id}: {selected:g}", flush=True)
        quiet_brace = _quiet_brace(model_id, calibration, quiet_episodes)
        # The force is frozen before either independent diagnostic panel is run.
        panel_for = partial(_panel, model_id, calibration, episodes=heldout_episodes)
        heldout_jobs = [pool.submit(panel_for, multiple=selected, seed=HELDOUT_SEED, brace=b) for b in (False, True)]
        stress_jobs = [
            pool.submit(panel_for, multiple=1.25 * selected, interval=1.9, seed=STRESS_SEED, brace=b)
            for b in (False, True)
        ]
        heldout = [job.result() for job in heldout_jobs]
        stress = [job.result() for job in stress_jobs]
    result = {
        **model_id.record(),
        "recovery_env_kwargs": {
            **load_stage_config(model_id, "recover")["env_kwargs"],
            "perturbation_capture_velocity_multiple": selected,
        },
        "quiet_calibration": calibration,
        "quiet_brace_check": quiet_brace,
        "selection_rule": "first ascending multiple with zero-command success <=0.5 and full-horizon survival >=0.25",
        "selected_capture_velocity_multiple": selected,
        "selection_panels": screens,
        "heldout_diagnostic_panels": heldout,
        "off_distribution_diagnostic_panels": stress,
    }
    checkpoint(result)
    for panel in heldout + stress:
        print(
            f"HELDOUT {model_id} {panel['controller_id']} {panel['perturbation']['capture_velocity_multiple']:g}: "
            f"{json.dumps(panel['summary'])}",
            flush=True,
        )
    return result


def _screen_panel(model_id: ModelId, calibration: dict[str, Any], episodes: int, multiple: float) -> dict[str, Any]:
    return _panel(model_id, calibration, multiple=multiple, episodes=episodes, seed=SELECTION_SEED)


def _candidates(screens: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        panel
        for panel in screens
        if panel["summary"]["episode_success_fraction"] <= 0.5 and panel["summary"]["full_horizon_fraction"] >= 0.25
    ]


def _episode_count(value: str) -> int:
    number = int(value)
    if not 2 <= number <= 200:
        raise argparse.ArgumentTypeError("episode count must be between 2 and 200 to preserve seed partitions")
    return number


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--hold-stage-dir", type=Path, help="trusted, certified Hold stage for this model")
    recovery_models = _recovery_models()
    parser.add_argument("--species", required=True, choices=sorted({model.species for model in recovery_models}))
    parser.add_argument(
        "--embodiment",
        required=True,
        choices=[embodiment for embodiment in EMBODIMENTS if any(m.embodiment == embodiment for m in recovery_models)],
    )
    parser.add_argument("--quiet-episodes", type=_episode_count, default=8)
    parser.add_argument("--screen-episodes", type=_episode_count, default=32)
    parser.add_argument("--heldout-episodes", type=_episode_count, default=40)
    parser.add_argument("--screen-workers", type=int, choices=range(1, 5), default=4)
    parser.add_argument("--checkpoint-dir", type=Path, help="Optional directory retaining intermediate evidence")
    args = parser.parse_args(argv)
    model_id = ModelId(args.species, args.embodiment)
    if model_id not in recovery_models:
        parser.error(f"{model_id} has no recover stage; models with one: {', '.join(map(str, recovery_models))}")
    from environments.shared.recovery_hold import uses_fixed_command_calibration

    if not uses_fixed_command_calibration(model_id):
        if args.hold_stage_dir is None:
            parser.error(f"{model_id} requires --hold-stage-dir with a certified Hold pair on the current plant")
        from environments.shared.result_bundle import refuse_output_inside_run

        try:
            refuse_output_inside_run(args.output, protected_dirs=[args.hold_stage_dir])
            measurement = certified_hold_measurement(model_id, args.hold_stage_dir)
            atomic_write_json(args.output, measurement, allow_nan=False)
        except (OSError, ValueError, RuntimeError) as exc:
            parser.error(str(exc))
        print(f"WROTE {args.output}")
        return
    if args.hold_stage_dir is not None:
        parser.error(f"{model_id} uses fixed-command calibration. Omit --hold-stage-dir.")
    arguments = (
        model_id,
        args.quiet_episodes,
        args.screen_episodes,
        args.heldout_episodes,
        args.screen_workers,
        str(args.checkpoint_dir) if args.checkpoint_dir is not None else None,
    )
    source_paths = _source_paths(model_id)
    provenance = {
        "working_tree_head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True).strip(),
        "python": sys.version,
        "versions": {name: importlib.metadata.version(name) for name in ("numpy", "mujoco", "gymnasium")},
        "source_sha256": {path: sha256_hex(REPO_ROOT / path) for path in source_paths},
        "arguments": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
    }
    measured = _run_model(arguments)
    result = {
        # 2 since decision D-D33: one model per run, named by species and embodiment.
        "schema_version": 2,
        "purpose": "Provisional physical task calibration from fixed-command PD nulls; no learned capability certification",
        "provenance": provenance,
        "reserved_publication_seed_range_untouched": [3042, 3081],
        "excluded_discovery_diagnostic_seed_ranges": [[4042, 4081], [5042, 5081]],
        "time_index_convention": (
            "Recovery delay is (recovery_step - push_end_step) * control_dt, as in the shared judge. "
            "States are sampled after env.step: zero delay means safe at the first judged post-push sample, "
            "not literally instantaneous physical recovery."
        ),
        "limitations": [
            "No certified hold or recover policy of the model was used for calibration.",
            "Fixed commands retain the model's built-in position-actuator PD feedback; they are not passive dynamics.",
            "Capture-velocity scaling uses a linear-inverted-pendulum approximation and home contact AABB, not a stability proof.",
            "Forces act at the selected massive body's center of mass, not the whole robot subtree center of mass.",
            "Safe-set tolerances and timing are provisional engineering choices and must be audited against future certified hold.",
            "Per-shove outcomes are correlated within an episode; confidence bounds are computed only across episodes.",
            "The separate held-out and stress panels characterize task difficulty, not publication-policy performance.",
        ],
        **measured,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, separators=(",", ":"), allow_nan=False) + "\n", encoding="utf-8")
    print(f"WROTE {args.output}", flush=True)


if __name__ == "__main__":
    main()
