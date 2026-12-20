"""Validate and launch a swimming run from the shared SB3 notebook."""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import tempfile
from contextlib import closing
from dataclasses import fields
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING

from environments.shared import swimmer_config
from environments.shared.swimmer_config import BEHAVIORS, SPECIES

if TYPE_CHECKING:
    from environments.shared.live_progress import ProgressObserver
    from notebook_support.sb3.session import TrainingConfig


def timestep_budget(config: TrainingConfig) -> int:
    return swimmer_config.timestep_budget(config.species, config.behavior, config.total_timesteps)


def run_tree(species: str, behavior: str) -> Path:
    """Location of a swimmer's runs relative to the log root."""
    if species not in SPECIES:
        raise ValueError(f"Unknown marine species: {species}")
    if behavior not in BEHAVIORS:
        raise ValueError(f"Choose a behavior for {species} from {', '.join(BEHAVIORS)}.")
    return Path("marine") / species / behavior


def validate(config: TrainingConfig) -> None:
    """Reject unsupported models and training options before touching storage."""
    run_tree(config.species, config.behavior)
    if config.embodiment != "anatomical":
        raise ValueError(f"{config.species} has no {config.embodiment!r} embodiment. Choose anatomical.")
    if config.mode == "view":
        return
    if config.mode != "train":
        raise ValueError("Choose train or view.")
    if config.algorithm.lower() != "ppo" or config.critic_phase:
        raise ValueError("Marine training requires ALGORITHM = 'ppo' and CRITIC_PHASE = False.")

    # Don't silently discard overrides that only the staged trainer understands.
    staged_options = {
        "n_envs",
        "verbose",
        "trunk_from",
        "retrain_from",
        "run_label",
        "run_id",
        "run_kind",
        "stage_override",
        "manual_vecnorm_path",
        "manual_load_mode",
    }
    overrides = [
        field.name.upper()
        for field in fields(config)
        if field.name in staged_options and getattr(config, field.name) != field.default
    ]
    if overrides:
        raise ValueError(f"Reset unsupported settings for {config.species} to their defaults: {', '.join(overrides)}.")

    if not isinstance(config.record_forces, bool):
        raise ValueError("Set RECORD_FORCES to True or False.")
    if not isinstance(config.allow_plant_change, bool):
        raise ValueError("Set ALLOW_PLANT_CHANGE to True or False.")
    try:
        seeds = [int(value) for value in config.eval_seeds.split()]
    except (AttributeError, ValueError) as exc:
        raise ValueError("Set EVAL_SEEDS to space-separated integers.") from exc
    swimmer_config.validate_run(
        timesteps=timestep_budget(config),
        has_checkpoint=bool(config.checkpoint_path.strip()),
        checkpoint_every=config.checkpoint_interval,
        seed=config.seed,
        eval_seeds=seeds,
        workers=config.eval_workers,
    )
    config.check_intervals()


def ensure_sources(root: Path, *, in_colab: bool, species: str) -> None:
    """Expand only a sparse Colab checkout. Never replace its cone or switch revisions."""
    swimmer = "examples/nanaimoteuthis_haggarti"
    shared = "examples/shared"
    if species not in SPECIES:
        raise ValueError(f"Unknown marine species: {species}")
    folders = [swimmer, shared]
    required = [root / swimmer / "model.xml", root / shared / "train_marine.py", root / shared / "still_seawater.xml"]
    if species == "keuppia_levante":
        folders.append("examples/keuppia_levante")
        required.extend(root / folders[-1] / name for name in ("swim.py", "model.xml"))
    if in_colab and not all(path.is_file() for path in required):
        sparse = subprocess.run(
            ["git", "config", "--bool", "--get", "core.sparseCheckout"], cwd=root, capture_output=True, text=True
        )
        if sparse.stdout.strip() == "true":
            subprocess.run(["git", "sparse-checkout", "add", *folders], cwd=root, check=True)
    if missing := [str(path) for path in required if not path.is_file()]:
        raise RuntimeError(f"Missing swimmer files {missing}. Check the checkout and REPO_REF, then rerun setup.")


def preflight(root: Path, config: TrainingConfig, *, in_colab: bool) -> dict:
    """Check the model once and return its interface and optional archive inspection."""
    validate(config)
    ensure_sources(root, in_colab=in_colab, species=config.species)
    archive = None
    if checkpoint := config.checkpoint_path.strip():
        from environments.shared.policy_loading import inspect_sb3_archive

        # The runner's working directory is the checkout, even when Jupyter starts in notebooks/.
        archive = inspect_sb3_archive(swimmer_config.checkpoint_file(root / checkpoint))

    # The examples package becomes available only after expanding the sparse checkout.
    from examples.shared.marine_plant import current_plant
    from examples.shared.train_marine import Task, check_checkpoint

    task = Task(config.species, config.behavior)
    if archive is not None:
        check_checkpoint(
            archive.path.read_bytes(),
            task,
            training=timestep_budget(config) > 0,
            allow_plant_change=config.allow_plant_change,
        )
        print(f"Checkpoint metadata verified: {archive.path}")
        print(f"Checkpoint plant checked against this checkout's plant {current_plant(config.species)['sha256'][:12]}")
    with closing(task.factory()) as env:
        if env.action_space.shape != (len(task.actions),):
            raise RuntimeError(f"Action space does not match the controls for {task.species}.")
        if not env.observation_space.shape or env.observation_space.shape[0] <= 0:
            raise RuntimeError(f"Empty observation space for {task.species}.")
        print(f"Observation shape {env.observation_space.shape} • Controls {', '.join(task.actions)}")
        checks = {"archive": archive, "observation_shape": env.observation_space.shape, "controls": task.actions}
        if config.behavior == "recover":
            env.reset(seed=config.seed)
            checks["recovery_force_n"] = abs(env.push)
        return checks


def baseline(config: TrainingConfig) -> dict:
    """Check one deterministic zero-action transition. Full neutral trials run with evaluation."""
    import numpy as np

    from examples.shared.train_marine import Task

    with closing(Task(config.species, config.behavior).factory()) as env:
        observation, _ = env.reset(seed=config.seed)
        if not env.observation_space.contains(observation) or not np.isfinite(observation).all():
            raise RuntimeError("Invalid observation at reset.")
        neutral = np.zeros(env.action_space.shape, dtype=env.action_space.dtype)
        if not env.action_space.contains(neutral):
            raise RuntimeError("Zero action is outside the action space.")
        observation, reward, terminated, truncated, info = env.step(neutral)
        # Both environments can return their previous finite observation on a physics failure.
        if info.get("physics_failure"):
            raise RuntimeError(f"Physics failure on the first zero action: {info.get('first_failure')}")
        if terminated or truncated or not np.isfinite(reward):
            raise RuntimeError("The first zero action ended the episode or produced a nonfinite reward.")
        if not env.observation_space.contains(observation) or not np.isfinite(observation).all():
            raise RuntimeError("Invalid observation after the first zero action.")
        print(f"Zero-action check • seed {config.seed} • one step • reward {reward:.4f}")
        return {"seed": config.seed, "steps": 1, "reward": float(reward), "info": info}


def run_swimming(root: Path, output: Path, args: list[str], *, on_progress: ProgressObserver | None = None) -> None:
    """Use the kernel's interpreter, with fresh BLAS settings and importable worker functions."""
    from environments.shared.file_io import read_json_object

    command = [
        sys.executable,
        "-m",
        "examples.shared.train_marine",
        "--output",
        str(output),
        *args,
    ]
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MPLBACKEND="Agg")
    print(f"Marine training results and checkpoints: {output}", flush=True)
    # Keep verbose CLI JSON and tracebacks off the notebook until needed. Poll the
    # compact progress file, never a growing log or a partially written checkpoint.
    last = None
    notify = None
    if on_progress is not None:
        from environments.shared.live_progress import progress_sink

        notify = progress_sink(on_progress)

    def show_progress() -> None:
        nonlocal last
        row = read_json_object(output / "progress.json")
        if not row or row == last:
            return
        last = row
        if notify is not None:
            notify(
                {
                    "state": row["state"],
                    "steps": row["total_decisions"],
                    "target": row["target_decisions"],
                    "unit": "timesteps",
                    "steps_per_second": row.get("decisions_per_second"),
                    "reward_mean": row.get("reward_mean"),
                    "latest_checkpoint": row.get("latest_checkpoint"),
                }
            )
        else:
            print(
                f"{row['state']} · {row['total_decisions']:,} / {row['target_decisions']:,} timesteps"
                f" · latest checkpoint: {row['latest_checkpoint'] or 'none yet'}",
                flush=True,
            )

    with (
        tempfile.TemporaryFile() as log,
        subprocess.Popen(
            command, cwd=root, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=os.name == "posix"
        ) as proc,
    ):
        try:
            while proc.poll() is None:
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    show_progress()
        except BaseException:
            # A notebook interrupt must stop parallel evaluation workers as well.
            if proc.poll() is None:
                if os.name == "posix":
                    os.killpg(proc.pid, signal.SIGTERM)
                else:
                    proc.terminate()
            raise
        if proc.returncode:
            log.seek(0)
            raise RuntimeError(f"Marine training exited with {proc.returncode}.\n{log.read().decode(errors='replace')}")
        # A short run can finish between polls. Report its final snapshot once.
        if notify is not None:
            show_progress()
    print(f"Screen complete. Reports saved in {output / 'reports'}")
    # Report only: the latest policy episodes' most saturated commands (and motors or fin forces, where recorded).
    try:
        from examples.shared.swim_saturation import saturation_block

        summary = read_json_object(output / "reports" / "summary.json") or {}
        if block := saturation_block(summary):
            print(block)
    except Exception as exc:  # noqa: BLE001 - a saturation summary must never fail a finished run
        print(f"Actuator saturation summary unavailable ({type(exc).__name__}).")


def train(
    root: Path,
    log_base: Path,
    config: TrainingConfig,
    *,
    in_colab: bool,
    on_progress: ProgressObserver | None = None,
    output: Path | None = None,
) -> Path:
    """Start a new run or evaluate a checkpoint into a fresh output directory."""
    validate(config)
    if config.mode != "train":
        raise ValueError("Viewing reports cannot start a training run.")
    ensure_sources(root, in_colab=in_colab, species=config.species)
    if output is None:
        output = log_base / run_tree(config.species, config.behavior) / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    args = [
        config.species,
        "--behavior",
        config.behavior,
        "--timesteps",
        str(timestep_budget(config)),
        "--checkpoint-every",
        str(config.checkpoint_interval),
        "--seed",
        str(config.seed),
        "--workers",
        str(config.eval_workers),
        "--eval-seeds",
        *config.eval_seeds.split(),
    ]
    if checkpoint := config.checkpoint_path.strip():
        args.extend(["--checkpoint", checkpoint])
    args.append("--record-forces" if config.record_forces else "--no-record-forces")
    if config.allow_plant_change:
        args.append("--allow-plant-change")
    if on_progress is None:
        run_swimming(root, output, args)
    else:
        run_swimming(root, output, args, on_progress=on_progress)
    return output
