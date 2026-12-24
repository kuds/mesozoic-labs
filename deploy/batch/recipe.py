"""Batch inputs shared by the lightweight launcher and the training worker."""

import re
from pathlib import Path

from environments.shared.run_tree import run_tree_name
from environments.shared.species_names import require_model_id, species_ids
from environments.shared.stage_manifest import StageManifestError, load_stage_manifest
from notebook_support.sb3 import marine_training
from notebook_support.sb3.session import TrainingConfig

MAX_ARCHIVE_BYTES = 8 * 1024**3  # Bound each ZIP transfer and its uncompressed copy on the worker.


def validate_bucket(name: str) -> None:
    if (
        not re.fullmatch("[a-z0-9][a-z0-9-]{1,61}[a-z0-9]", name)
        or name.startswith("goog")
        or "google" in name
        or "g00gle" in name
    ):
        raise ValueError("Use a bare GCS_BUCKET name of 3–63 lowercase letters, digits or hyphens")


def batch_species():
    return (*species_ids(), *marine_training.SPECIES)


def destination(species: str, kind: str, behavior: str = TrainingConfig.behavior) -> str:
    if species in marine_training.SPECIES:
        if kind != "screen":
            raise ValueError("Swimmers use experimental screens. Use --total-timesteps 5120 for a short run.")
        return marine_training.run_tree(species, behavior).as_posix()
    model = require_model_id(species, "anatomical")
    return (model.path(Path()) / run_tree_name("ppo", run_kind=kind)).as_posix()


def valid_run_name(name):
    return name != "auto" and re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]{0,254}", name) is not None


def pack_runs(run_id, seeds):
    """Name one independent run per seed. Three leave one CPU of an e2-standard-4 for transfers."""
    if not 2 <= len(seeds) <= 3 or len(set(seeds)) != len(seeds):
        raise ValueError("Pack two or three different seeds on one VM")
    return {seed: f"{run_id}-s{seed}" for seed in seeds}


def normalize(species, behavior=None, trunk_from=None, *, kind=TrainingConfig.run_kind):
    """Resolve the same deliverable as the managed session, including its parent requirement."""
    if species in marine_training.SPECIES:
        if trunk_from not in (None, ""):
            raise ValueError("Swimmers use --checkpoint-path instead of --trunk-from")
        behavior = TrainingConfig.behavior if behavior is None else behavior
        marine_training.run_tree(species, behavior)
        return behavior, ""
    manifest = load_stage_manifest(require_model_id(species, "anatomical"))
    try:
        target = manifest.resolve_behavior(TrainingConfig.behavior if behavior is None else behavior)
    except StageManifestError as exc:
        raise ValueError(str(exc)) from exc
    if not target.warm_start_from:
        if trunk_from not in (None, "", "auto"):
            raise ValueError("Hold starts from scratch and takes no parent run")
        return target.id, ""
    if trunk_from is None:
        trunk_from = TrainingConfig.trunk_from
    if kind == "certify" and not trunk_from:
        raise ValueError("Certification needs a prerequisite run ID or auto")
    if trunk_from not in ("", "auto") and not valid_run_name(trunk_from):
        raise ValueError("Use a parent run ID or auto for --trunk-from, without a path")
    return target.id, trunk_from


SWIMMER_OPTIONS = {
    "total_timesteps",
    "checkpoint_every",
    "eval_freq",
    "checkpoint_path",
    "eval_seeds",
    "eval_workers",
    "record_forces",
    "allow_plant_change",
}


def staged_config(species, kind, checkpoint_every, eval_freq, **settings):
    """Resolve the same save and evaluation intervals for previews and workers."""
    config = TrainingConfig.from_form(
        species=species,
        embodiment="anatomical",
        run_kind=kind,
        checkpoint_every=checkpoint_every,
        eval_freq=eval_freq,
        use_google_drive=False,
        auto_disconnect=False,
        **settings,
    )
    config.check_intervals()
    return config


def screen_config(species, seed, behavior, options):
    """Apply the notebook's parsing, defaults and validation before provisioning a VM."""
    if not isinstance(options, dict) or options.keys() - SWIMMER_OPTIONS or species not in marine_training.SPECIES:
        raise ValueError("Invalid swimmer options")
    config = TrainingConfig.from_form(
        **options,
        species=species,
        embodiment="anatomical",
        seed=seed,
        behavior=behavior,
        use_google_drive=False,
        auto_disconnect=False,
    )
    if not isinstance(config.checkpoint_path, str):
        raise ValueError("Expected a swimmer checkpoint path")
    marine_training.validate(config)
    if config.checkpoint_path:
        checkpoint_source(config)
    return config


def checkpoint_source(config):
    """A trusted policy in a published run below logs/marine/<species>/."""
    source, _, tail = config.checkpoint_path.partition("/")
    run, _, file = tail.partition("/")
    name = file.removesuffix(".zip")
    if (
        not valid_run_name(run)
        or not (source == config.behavior or (source == "hold" and marine_training.timestep_budget(config) > 0))
        or (name != source and not re.fullmatch(rf"checkpoints/{source}-[0-9]+", name))
    ):
        raise ValueError(
            "Use --checkpoint-path BEHAVIOR/RUN_ID/BEHAVIOR.zip or a matching checkpoints/BEHAVIOR-STEP.zip"
        )
    return destination(config.species, "screen", source), run, name + ".zip"
