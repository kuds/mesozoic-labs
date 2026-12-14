"""One continuous robot load trial per scenario. No automatic reset, warm start or training.

A fresh evaluation environment is validated before each counterfactual. Each
scenario changes one parameter from the same seeded baseline. A longer horizon
only moves the time limit. Electrical and thermal estimates require bench
data and remain separate from certification and component qualification.
"""

from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import Any

import numpy as np

from .. import robot_hardware
from ..config import get_git_commit, load_stage_config
from ..constants import PUBLICATION_SEED_START
from ..gait.morphology import Morphology
from ..gait.recorder import SubstepContactRecorder
from ..gait.robot_ratings import rating_profile
from ..model_id import ModelId
from ..policy_loading import resolve_vecnorm_path
from ..result_bundle import sha256_file
from ..species_registry import env_class
from ..stage_manifest import resolve_stage_key
from ..stance_diagnostics import policy_raw_mean
from ..task_fingerprint import stage_task_fingerprint, validate_model_task
from .episode_trace import TracePolicy, load_trace_policy

REPLAY_SCHEMA = "mesozoic.robot-load-replay/v2"
REPLAY_FILENAME = "robot_load_replay.json"


def _add_payload(env: Any, kg: float) -> None:
    """Use the training payload convention while keeping *all* other evaluation draws.

    Apply after the per-body draws and before reset's first forward pass. The
    existing randomizer's training flag would also switch on total mass draws.
    """
    import mujoco

    from ..episode_physics import GEOMETRIC_STAT_FIELDS, payload_body

    begin = env._begin_episode

    def begin_loaded(seed: int | None) -> None:
        begin(seed)
        model = env.model
        body = payload_body(model)
        mass = float(model.body_mass[body])
        if mass <= 0:
            raise ValueError("The payload needs a massive body")
        model.body_mass[body] += kg
        model.body_inertia[body] *= (mass + kg) / mass
        geometry = {k: np.copy(getattr(model.stat, k)) for k in GEOMETRIC_STAT_FIELDS}
        mujoco.mj_setConst(model, mujoco.MjData(model))
        for name, value in geometry.items():
            setattr(model.stat, name, value)

    env._begin_episode = begin_loaded


def _target_play(env: Any, gap_deg: float) -> None:
    """Apply a play operator to servo targets before delay, starting at the reset control.

    A reversal consumes the full gap before the output reverses. This probes
    lost motion at the joint target. It does not simulate gear tooth impacts.
    """
    original = env._scale_action
    previous: np.ndarray = env.data.ctrl.copy()
    half = math.radians(gap_deg) / 2

    def with_play(action: np.ndarray) -> np.ndarray:
        target = original(action)
        np.clip(previous, target - half, target + half, out=previous)
        return previous.copy()

    env._scale_action = with_play


def _configure(
    env: Any, name: str, value: float, hardware: robot_hardware.HardwareProfile | None, spring_group: str
) -> None:
    """Modify this trial's disposable environment only, before the single reset."""
    if name == "payload_kg":
        _add_payload(env, value)
    elif name == "delay_ms":
        seconds = value / 1000
        env._configure_actuation_delay((seconds, seconds), seconds)
    elif name == "stiffness_scale":
        # The controller's reset observation already depends on spring forces.
        if hardware is None or spring_group not in hardware.spring_groups:
            raise ValueError(f"No configured spring group {spring_group!r}")
        indices = [env.model.joint(joint).id for joint in hardware.spring_groups[spring_group]]
        env.model.jnt_stiffness[indices] *= value


def _replay_hardware(
    model_id: ModelId, revision: int, env: Any
) -> tuple[robot_hardware.HardwareProfile | None, str | None]:
    """Resolve against the unmodified baseline plant once for all paired trials."""
    hardware = robot_hardware.resolve_hardware(model_id, revision)
    if hardware is None:
        return None, f"Missing or invalid hardware profile for {model_id} physics revision {revision}"
    try:
        robot_hardware.validate_bindings(hardware, env.model, Morphology.from_env(env, model_id).labels)
    except ValueError as exc:
        return None, f"Incompatible hardware profile: {exc}"
    return hardware, None


def _trial(
    env: Any,
    model_id: ModelId,
    *,
    seed: int,
    duration_s: float,
    settle_steps: int,
    policy: TracePolicy | None,
    fixed: np.ndarray | None,
    scenario: str,
    value: float,
    hardware: robot_hardware.HardwareProfile | None = None,
    spring_group: str = "ankle",
    calibration: dict[str, Any] | None = None,
) -> dict[str, Any]:
    from ..robot_eval import power_report, robot_load_report

    # Only trainers change an environment's role. Replays use fresh evaluation environments.
    if env.training_rollouts:
        raise ValueError("A load replay requires a fresh evaluation environment")
    stage_steps = int(env.max_episode_steps)
    dt = float(env.dt)
    steps = round(duration_s / dt)
    if steps < 1 or abs(steps * dt - duration_s) > 1e-9:
        raise ValueError(f"Duration must be a positive whole number of {dt:g} s control intervals")
    env.max_episode_steps = steps
    _configure(env, scenario, value, hardware, spring_group)
    obs, _ = env.reset(seed=seed)
    if scenario == "backlash_deg":
        _target_play(env, value)
    command = env._command_state
    morphology = Morphology.from_env(env, model_id)
    clips = np.zeros(env.model.nu, dtype=int)
    measured = 0
    with SubstepContactRecorder(env, morphology).record_robot_loads(hardware=hardware) as recorder:
        for _ in range(steps):
            action = fixed
            if policy is not None:
                observation = policy.observation(obs)
                prediction, _state = policy.model.predict(observation, deterministic=True)
                action = np.asarray(prediction, dtype=np.float64).ravel()
                raw = policy_raw_mean(policy.model, observation)
                if raw is not None and raw.shape == action.shape and np.isfinite(raw).all():
                    clips += np.abs(raw) > 1
                    measured += 1
            obs, reward, terminated, truncated, info = env.step(action)
            recorder.end_step(action, reward)
            if terminated or truncated:
                break
        reason = str(info.get("termination_reason") or ("terminated" if terminated else "time_limit"))
        trace = recorder.end_episode(terminated=terminated, truncated=truncated, termination_reason=reason)
    forces = trace.actuator_force_substep
    if forces is None:
        raise RuntimeError("Missing physics-step drive measurements in robot replay")
    report = robot_load_report(
        trace,
        env,
        model_id,
        settle_steps,
        physics_revision=hardware.physics_revision if hardware else None,
        hardware=hardware,
    )
    power = power_report(trace, report["drives"], calibration)
    for index, row in enumerate(report["drives"]):
        row["policy_clipped_fraction"] = float(clips[index] / measured) if measured == trace.length else None
    # This prefix provides a reproducible comparison to an ordinary stage rollout.
    prefix = min(stage_steps, trace.length)
    digest = hashlib.sha256(np.ascontiguousarray(forces[:prefix], dtype="<f8")).hexdigest()
    return {
        "scenario": scenario,
        "steps": trace.length,
        "elapsed_s": trace.length * dt,
        "control_dt_s": dt,
        "physics_dt_s": float(env.model.opt.timestep),
        "terminated": bool(terminated),
        "truncated": bool(truncated),
        "termination_reason": reason,
        "fell": bool(terminated) if reason != "nonfinite_state" else None,
        "initial_speed_mps": float(command.desired_speed) if command is not None else None,
        "initial_heading_rad": float(command.desired_heading) if command is not None else None,
        "total_mass_kg": float(env.model.body_subtreemass[morphology.root_body]),
        "payload_kg": value
        if scenario == "payload_kg"
        else float((env.episode_physics_factors or {}).get("payload_kg", 0)),
        "delay_ms": (env.actuation_delay_steps or 0) * float(env.model.opt.timestep) * 1000,
        "spring_group": spring_group if scenario == "stiffness_scale" else None,
        "stiffness_scale": value if scenario == "stiffness_scale" else 1.0,
        "ankle_stiffness_scale": value if scenario == "stiffness_scale" and spring_group == "ankle" else 1.0,
        "target_play_gap_deg": value if scenario == "backlash_deg" else 0.0,
        "stage_prefix_steps": prefix,
        "stage_prefix_torque_sha256": digest,
        "power": power,
        **report,
    }


def _differences(baseline: dict[str, Any], trial: dict[str, Any]) -> dict[str, Any]:
    """Only compare exposures across matched durations, pairing by drive name."""
    changes: dict[str, Any] = {"elapsed_s": trial["elapsed_s"] - baseline["elapsed_s"], "drives": None, "power": None}
    if baseline["steps"] == trial["steps"]:
        reference = {row["actuator"]: row for row in baseline["drives"]}
        fields = (
            "peak_nm",
            "demand_peak_nm",
            "rms_nm",
            "rolling_1s_rms_nm",
            "rolling_5s_rms_nm",
            "torque_squared_n2m2s",
            "reference_phase_rms_a",
            "reference_copper_mean_w",
            "reference_copper_energy_j",
            "reference_above_rated_speed_ms",
            "phase_peak_a",
            "loss_energy_j",
            "case_peak_c",
            "winding_peak_c",
        )
        changes["drives"] = {
            row["actuator"]: {
                key: row[key] - original[key] if row.get(key) is not None and original.get(key) is not None else None
                for key in fields
            }
            for row in trial["drives"]
            if (original := reference.get(row["actuator"]))
        }
        changes["power"] = {
            key: trial["power"][key] - baseline["power"][key]
            if trial["power"].get(key) is not None and baseline["power"].get(key) is not None
            else None
            for key in ("peak_bus_a", "peak_regen_a", "peak_sag_v", "energy_wh")
        }
    return changes


def build_robot_load_replay(
    model_id: ModelId,
    stage: str | int,
    *,
    controller: str,
    seed: int = PUBLICATION_SEED_START,
    duration_s: float = 60.0,
    model_path: str | None = None,
    vecnorm_path: str | None = None,
    stiffness_scale: float | None = None,
    spring_group: str | None = None,
    backlash_deg: float | None = None,
    payload_kg: float | None = None,
    delay_ms: float | None = None,
    bench_path: Path | None = None,
) -> dict[str, Any]:
    """Run a baseline and one independent comparison for each supplied parameter."""
    from ..plant_contract import current_plant_identity, validate_environment_plant
    from ..robot_calibration import load_bench

    if model_id.embodiment != "robot":
        raise ValueError("Replay requires a robot embodiment")
    if not math.isfinite(duration_s) or duration_s <= 0:
        raise ValueError("Duration must be finite and positive")
    if spring_group is not None and stiffness_scale is None:
        raise ValueError("--spring-group requires --stiffness-scale")
    if spring_group is None:
        spring_group = "ankle"
    scenarios = {"baseline": 0.0}
    for name, value in (
        ("stiffness_scale", stiffness_scale),
        ("backlash_deg", backlash_deg),
        ("payload_kg", payload_kg),
        ("delay_ms", delay_ms),
    ):
        if value is not None:
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
            scenarios[name] = value
    if controller == "checkpoint":
        if not model_path or not vecnorm_path or not model_path.endswith(".zip"):
            raise ValueError("Checkpoint replay requires --model (.zip) and its matching --vecnorm (.pkl)")
        expected = resolve_vecnorm_path(model_path, None, allow_unnormalized=False)
        if not expected or Path(expected).resolve() != Path(vecnorm_path).resolve():
            raise ValueError(f"VecNormalize file does not match this checkpoint. Expected {expected}")
    elif controller not in ("guide", "zero") or model_path or vecnorm_path:
        raise ValueError("Use guide or zero without checkpoint files, or checkpoint with both files")

    stage_id = resolve_stage_key(model_id, stage).id
    config = load_stage_config(model_id, stage_id)
    kwargs = config["env_kwargs"]
    settle_steps = int(config["curriculum_kwargs"].get("settle_steps", 0))
    identity = current_plant_identity(model_id)
    task = stage_task_fingerprint(model_id, stage_id, stage_config=config, plant_identity=identity)
    cls = env_class(model_id)
    policy = None
    fixed = None
    checkpoint = None
    if model_path and vecnorm_path:
        policy = load_trace_policy(model_path, vecnorm_path, lambda: cls(**kwargs), plant_identity=identity)
        validate_model_task(policy.model, task, mode="resume_same_stage", artifact=model_path)
        checkpoint = {
            "model": model_path,
            "model_sha256": sha256_file(model_path),
            "vecnorm": vecnorm_path,
            "vecnorm_sha256": sha256_file(vecnorm_path),
            "normalization": policy.normalization,
        }
    elif controller == "guide":
        bias = getattr(cls, "initial_action_bias", lambda kw: None)(kwargs)
        if bias is None:
            raise ValueError("The fixed guide requires the guided Triceratops locomote stage")
        fixed = np.asarray(bias, dtype=np.float64)
    else:
        fixed = np.zeros(identity.nu)
    trials: list[dict[str, Any]] = []
    hardware = None
    hardware_reason = None
    calibration = None
    for scenario, value in scenarios.items():
        with cls(**kwargs) as env:
            validate_environment_plant(env, identity, artifact="robot load replay before scenario changes")
            if not trials:
                hardware, hardware_reason = _replay_hardware(model_id, identity.physics_revision, env)
                if hardware_reason and (bench_path is not None or stiffness_scale is not None):
                    raise ValueError(hardware_reason)
                if stiffness_scale is not None and hardware is not None and spring_group not in hardware.spring_groups:
                    raise ValueError(f"No configured spring group {spring_group!r} for {model_id}")
                if bench_path is not None:
                    calibration = load_bench(bench_path, model_id, identity.physics_revision, hardware=hardware)
            trial = _trial(
                env,
                model_id,
                seed=seed,
                duration_s=duration_s,
                settle_steps=settle_steps,
                policy=policy,
                fixed=fixed,
                scenario=scenario,
                value=value,
                hardware=hardware,
                spring_group=spring_group,
                calibration=calibration,
            )
            if trials:
                trial["delta_vs_baseline"] = _differences(trials[0], trial)
            trials.append(trial)

    return {
        "schema": REPLAY_SCHEMA,
        **model_id.record(),
        "stage": stage_id,
        "source_task_sha256": task["task_sha256"],
        "source_plant": identity.to_dict(),
        "hardware_profile": hardware.record() if hardware else None,
        "hardware_digest": hardware.digest if hardware else None,
        "hardware_reason": hardware_reason,
        "rating_profile": rating_profile(model_id, identity.physics_revision, hardware=hardware),
        "calibration": calibration,
        "git_commit": get_git_commit(),
        "seed": seed,
        "duration_s": duration_s,
        "settle_steps": settle_steps,
        "controller": controller,
        "fixed_action": fixed.tolist() if fixed is not None else None,
        "checkpoint": checkpoint,
        "scope": (
            "Simulated loads. Each trial starts at the calibrated ambient temperature and state of charge. "
            "Only supported channels have estimates. Thermal equilibrium is unknown."
            if calibration is not None
            else "Simulated loads and available provisional references only. Calibrated current, battery use and temperature are unknown."
        ),
        "trials": trials,
    }
