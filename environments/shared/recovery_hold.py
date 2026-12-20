"""Reproduce the posture limits of a qualified Hold policy on the same physical plant."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from .config import build_env, load_stage_config
from .constants import PUBLICATION_SEED_START
from .curriculum.gate_schema import gate_config_sha256, gate_config_view
from .curriculum.stance_heading_gate import (
    STANCE_HEADING_GATE_KIND,
    STANCE_HEADING_PANEL_CSV,
    STANCE_HEADING_REPORT_JSON,
)
from .episode_outcome import survived_horizon
from .file_io import read_json_object, sha256_file
from .model_id import ModelId
from .plant_contract import current_plant_identity
from .record_fields import is_sha256_digest
from .recovery_evaluation import posture_sample, quiet_posture_thresholds
from .run_layout import STAGE_CONFIG_FILENAME, StageLayout
from .task_fingerprint import stage_task_fingerprint

# Use starts separate from selection, certification and the brace reference.
QUIET_SEEDS = range(12042, 12062)
REFERENCE_SCHEMA = "mesozoic.recovery-hold-reference/v1"


def uses_fixed_command_calibration(model_id: ModelId) -> bool:
    """Both Compsognathus models have measured fixed-command references."""
    return model_id in {
        ModelId("compsognathus_longipes", "anatomical"),
        ModelId("compsognathus_longipes", "robot"),
    }


def _quiet_window(model: ModelId) -> tuple[int, int]:
    """Use the exact settling interval and horizon judged by this model's Hold gate."""
    hold = load_stage_config(model, "hold")
    settle = int(hold["curriculum_kwargs"]["settle_steps"])
    horizon = int(hold["env_kwargs"]["max_episode_steps"])
    if not 0 <= settle < horizon:
        raise ValueError(f"invalid quiet Hold window for {model}")
    return settle, horizon


def _reference_identity(model: ModelId) -> dict[str, Any]:
    plant = current_plant_identity(model).to_dict()
    hold = load_stage_config(model, "hold")
    return {
        **model.record(),
        "plant_identity": plant,
        "hold_task_sha256": stage_task_fingerprint(model, "hold", plant_identity=plant)["task_sha256"],
        "hold_gate_sha256": gate_config_sha256(gate_config_view(hold["curriculum_kwargs"])),
        "task_sha256": stage_task_fingerprint(model, "recover", plant_identity=plant)["task_sha256"],
    }


def _certified_pair(stage_dir: Path, identity: Mapping[str, Any]) -> tuple[Path, Path, dict[str, str]]:
    """Recheck the current heading gate and its chosen pair before loading any policy."""
    from .curriculum.checkpoints import select_handoff_checkpoint
    from .reporting.gates import evaluate_stage_gate
    from .result_bundle import read_gate_verdict, verdict_is_reusable
    from .result_bundle.evidence import _validate_stance_heading_panel_evidence

    model = ModelId.from_record(identity)
    layout = StageLayout(stage_dir)
    verdict = read_gate_verdict(stage_dir)
    if (
        not verdict
        or not verdict_is_reusable(verdict)
        or not model.matches(verdict)
        or verdict.get("stage_id") != "hold"
    ):
        raise ValueError(f"{stage_dir} must contain a certified Hold verdict for {model}")
    if (
        verdict.get("gate_kind") != STANCE_HEADING_GATE_KIND
        or verdict.get("gate_sha256") != identity["hold_gate_sha256"]
        or verdict.get("task_sha256") != identity["hold_task_sha256"]
    ):
        raise ValueError("Hold verdict is for another gate, task or plant")
    handoff = select_handoff_checkpoint(layout.checkpoints)
    if handoff is None:
        raise ValueError("certified Hold pair is missing")
    _, stem, stats = handoff
    checkpoint, vecnorm = Path(stem + ".zip"), Path(stats)
    pair = {"checkpoint_sha256": sha256_file(checkpoint), "normalization_sha256": sha256_file(vecnorm)}
    if any(verdict.get(key) != value for key, value in pair.items()):
        raise ValueError("chosen Hold pair differs from its certified checkpoint or normalization")
    config = load_stage_config(model, "hold")
    curriculum = config["curriculum_kwargs"]
    report_path = layout.file(STANCE_HEADING_REPORT_JSON)
    passed, failures = evaluate_stage_gate(
        curriculum, {}, stage="hold", stage_dir=stage_dir, stance_report=read_json_object(report_path)
    )
    if not passed:
        raise ValueError(f"Hold certificate no longer passes: {failures}")
    panel_path = layout.file(STANCE_HEADING_PANEL_CSV)
    _validate_stance_heading_panel_evidence(
        panel_path,
        curriculum,
        env_kwargs=config["env_kwargs"],
        stage="hold",
        panel_seed_start=PUBLICATION_SEED_START,
        certified_hash=pair["checkpoint_sha256"],
        certified_normalization=pair["normalization_sha256"],
        model_id=model,
        task_sha256=identity["hold_task_sha256"],
    )
    record = read_json_object(layout.file(STAGE_CONFIG_FILENAME)) or {}
    return (
        checkpoint,
        vecnorm,
        {
            **pair,
            "algorithm": str(record.get("algorithm", "")).lower(),
            "report_sha256": sha256_file(report_path),
            "panel_sha256": sha256_file(panel_path),
        },
    )


def measure_hold_reference(stage_dir: Path, *, model_id: ModelId) -> dict[str, Any]:
    """Collect quiet physics only. No pushed trajectories or recovery policy enter this measurement."""
    from .harnesses.freeze_recovery_gate import policy_controller

    identity = _reference_identity(model_id)
    settle_steps, horizon = _quiet_window(model_id)
    checkpoint, vecnorm, source = _certified_pair(stage_dir, identity)
    episodes = []
    with build_env(model_id, "hold") as env:
        if env.perturbation_capture_velocity_multiple or env.max_episode_steps != horizon:
            raise ValueError(f"the quiet reference requires an unpushed {horizon}-step Hold task")
        predict = policy_controller(
            checkpoint,
            vecnorm,
            action_space=env.action_space,
            algorithm=source["algorithm"],
            expected_model_id=model_id,
            expected_stage="hold",
            inference="sb3",
        )
        for seed in QUIET_SEEDS:
            obs, _ = env.reset(seed=seed)
            samples = []
            for length in range(1, horizon + 1):
                obs, _, terminated, truncated, _ = env.step(predict(obs))
                if length > settle_steps:
                    samples.append(posture_sample(env))
                if terminated or truncated:
                    break
            if not truncated or not survived_horizon(length, horizon, terminated=terminated):
                raise ValueError(f"Hold failed the quiet reference at seed {seed}, step {length}")
            episodes.append(
                {"seed": seed, "terminated": False, "truncated": True, "length": length, "samples": samples}
            )
        return {
            "schema": REFERENCE_SCHEMA,
            **identity,
            "source": source,
            "control_dt_s": float(env.dt),
            "settle_steps": settle_steps,
            "episodes": episodes,
        }


def hold_reference_profile(
    measurement: bytes, *, model_id: ModelId, measurement_artifact: str, calibration_id: str
) -> dict[str, Any]:
    """Assemble and verify the complete measured judge. Re-run this derivation when loading it."""
    from .curriculum.gate_resolver import REQUIRED_PAIRED_NULLS
    from .recovery_calibration import CAPABILITY_KEYS, PROFILE_SCHEMA

    raw = json.loads(measurement)
    identity = _reference_identity(model_id)
    settle_steps, horizon = _quiet_window(model_id)
    if not isinstance(raw, dict) or raw.get("schema") != REFERENCE_SCHEMA or not calibration_id.strip():
        raise ValueError(f"{model_id} recovery requires a certified Hold measurement and a calibration ID")
    if any(raw.get(key) != expected for key, expected in identity.items()):
        raise ValueError("certified Hold reference model, plant, task or gate changed")
    source = raw["source"]
    if (
        not isinstance(source, dict)
        or source.get("algorithm") not in ("ppo", "sac")
        or not all(
            is_sha256_digest(source.get(k))
            for k in ("checkpoint_sha256", "normalization_sha256", "report_sha256", "panel_sha256")
        )
    ):
        raise ValueError("missing certified Hold pair or panel provenance")
    provenance = raw.get("provenance")
    if not isinstance(provenance, dict) or not isinstance(provenance.get("source_sha256"), dict):
        raise ValueError("missing measurement source hashes")
    if raw["settle_steps"] != settle_steps or len(raw["episodes"]) != len(QUIET_SEEDS):
        raise ValueError("incomplete certified Hold quiet reference")
    blocks = []
    for seed, episode in zip(QUIET_SEEDS, raw["episodes"], strict=True):
        samples = np.asarray(episode["samples"])
        if (
            episode["seed"] != seed
            or episode["terminated"] is not False
            or episode["truncated"] is not True
            or episode["length"] != horizon
            or samples.shape != (horizon - settle_steps, 4)
            or samples.dtype.kind not in "fiu"
            or (samples < 0).any()
        ):
            raise ValueError(f"invalid quiet Hold evidence for seed {seed}")
        blocks.append(samples)
    reference, quantiles, safe = quiet_posture_thresholds(np.concatenate(blocks))
    if min(quantiles.values()) <= 0 or safe["height_error_max_m"] >= reference or safe["tilt_max_rad"] >= np.pi / 2:
        raise ValueError("quiet Hold reference produced invalid posture limits")
    config = load_stage_config(model_id, "recover")
    with build_env(model_id, "recover") as env:
        if raw["control_dt_s"] != env.dt or not env.healthy_z_range[0] < reference < env.healthy_z_range[1]:
            raise ValueError("quiet Hold clock or settled height does not match this recover task")
    return {
        "schema": PROFILE_SCHEMA,
        **model_id.record(),
        "calibration_id": calibration_id,
        "status": "certified Hold reference, recovery qualification pending",
        "control_dt_s": raw["control_dt_s"],
        "height_reference_m": reference,
        "safe_set": safe,
        "recovery_env_kwargs": config["env_kwargs"],
        "capability_spec": {key: config["curriculum_kwargs"][key] for key in sorted(CAPABILITY_KEYS)},
        "required_paired_nulls": list(REQUIRED_PAIRED_NULLS),
        "plant_identity": identity["plant_identity"],
        "task_sha256": identity["task_sha256"],
        "provenance": {
            "method": "certified Hold, post-settle median height and 1.5 times quiet p99.9",
            "measurement_artifact": measurement_artifact,
            "measurement_uncompressed_sha256": "sha256:" + hashlib.sha256(measurement).hexdigest(),
            "hold_task_sha256": identity["hold_task_sha256"],
            "hold_gate_sha256": identity["hold_gate_sha256"],
            "source": source,
            "quiet_seed_range": [QUIET_SEEDS.start, QUIET_SEEDS.stop - 1],
            "settle_steps": settle_steps,
            "quiet_p99_9": quantiles,
        },
    }
