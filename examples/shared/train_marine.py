"""Train a free-swimming PPO policy and compare checkpoints with neutral controls at two timesteps."""

import argparse
import hashlib
import io
import json
import platform
import zipfile
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import partial
from importlib.metadata import version
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TypedDict

from environments.shared import swimmer_config
from environments.shared.episode_ledger import EpisodeLedger
from environments.shared.file_io import atomic_write_json, read_json_object
from environments.shared.sb3_runtime import configure_tensorboard
from examples.nanaimoteuthis_haggarti.evaluate_hold import evaluate_pair, summarize_pairs
from examples.nanaimoteuthis_haggarti.hold import FinHoldEnv
from examples.nanaimoteuthis_haggarti.motion import save_trace
from examples.nanaimoteuthis_haggarti.motion_metrics import summarize_motion
from examples.nanaimoteuthis_haggarti.physics import NET_WEIGHT_FRACTION as FIN_NET_WEIGHT_FRACTION

from .marine_plant import check_plant, current_plant, plant_fingerprint
from .swim_screen import DECISION_S, FOLLOW_COMMAND_SCHEMA, action_names
from .swimming import BEHAVIORS, FIN, SPECIES, SwimmingEnv
from .zero_cache import ZeroCache

HEADING_PILOT_TIMESTEPS = 4096


class _PPOSettings(TypedDict):
    n_steps: int
    batch_size: int
    gamma: float
    gae_lambda: float


# Preserve the 51.2 s rollout and effective discount/trace horizons of the 10 Hz recipe.
PPO_KWARGS: _PPOSettings = {
    "n_steps": swimmer_config.ROLLOUT_STEPS,
    "batch_size": 64,
    "gamma": 0.995 ** (DECISION_S / 0.1),
    "gae_lambda": 0.95 ** (DECISION_S / 0.1),
}


@dataclass(frozen=True)
class Task:
    species: str = FIN
    behavior: str = "hold"

    @property
    def fin_hold(self):
        return self.species == FIN and self.behavior == "hold"

    @property
    def command_metadata(self):
        return {"command_schema": FOLLOW_COMMAND_SCHEMA} if self.behavior == "follow_direction" else {}

    @property
    def factory(self):
        return FinHoldEnv if self.fin_hold else partial(SwimmingEnv, self.species, self.behavior)

    @property
    def actions(self):
        return action_names(self.species)

    @property
    def net_weight_fraction(self) -> float:
        """The species' own weight in water over weight in air, as its plant applies it."""
        if self.species == FIN:
            return FIN_NET_WEIGHT_FRACTION
        from examples.keuppia_levante.swim import NET_WEIGHT_FRACTION

        return NET_WEIGHT_FRACTION

    def report(self, root: Path, *, intermediate: Path | None = None):
        if self.fin_hold:
            from examples.nanaimoteuthis_haggarti.report import build_report, plot_progress

            if intermediate:
                return plot_progress(root, intermediate, root / "reports")
            return build_report([root], root / "reports")
        from .swim_report import build_report as swim_report

        return swim_report(root)


def check_checkpoint(archive: bytes, task: Task, *, training: bool, allow_plant_change: bool) -> Task:
    """Check the task and plant in SB3's JSON before loading any policy or launching a notebook job."""
    from environments.shared.policy_loading import PolicyLoadError

    try:
        with zipfile.ZipFile(io.BytesIO(archive)) as contents:
            data = json.loads(contents.read("data"))
    except (KeyError, OSError, ValueError, zipfile.BadZipFile) as exc:
        raise PolicyLoadError(f"Cannot read swimming checkpoint metadata: {exc}") from exc
    if (
        not isinstance(data, dict)
        or data.get("marine_species") not in SPECIES
        or data.get("marine_behavior") not in BEHAVIORS
    ):
        raise ValueError("Checkpoint requires valid marine_species and marine_behavior tags.")
    source = Task(data["marine_species"], data["marine_behavior"])
    # The CLI and the report loader can define Task in __main__ and in the package.
    # Match the stored fields across both entry points. Only training can switch tasks from Hold.
    from_hold = training and source.behavior == "hold"
    if source.species != task.species or (source.behavior != task.behavior and not from_hold):
        raise ValueError(f"Checkpoint for {source} cannot be used for {task}")
    if source.behavior == "follow_direction" and data.get("marine_command_schema") != FOLLOW_COMMAND_SCHEMA:
        raise ValueError("Checkpoint lacks the current 3D follow_direction commands. Start fresh or train from Hold.")
    check_plant(data.get("marine_plant"), current_plant(task.species), allow=allow_plant_change)
    # SB3 restores the stored rollout and discount settings even after a plant override.
    if training and data.get("marine_decision_s") != DECISION_S:
        raise ValueError("Checkpoint has a different or unknown decision interval. Start fresh for training.")
    return source


def _load_policy(archive: bytes, task: Task, *, allow_plant_change: bool = False, **kwargs):
    """Inspect and load the same frozen bytes the screen hashes, even on mounted storage."""
    source = check_checkpoint(
        archive, task, training=kwargs.get("env") is not None, allow_plant_change=allow_plant_change
    )
    return _load_checked_policy(archive, source, task, **kwargs)


def _load_checked_policy(archive: bytes, source: Task, task: Task, **kwargs):
    from environments.shared.policy_loading import load_sb3_model, neutralize_command_columns

    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "hold.zip"
        path.write_bytes(archive)
        model = load_sb3_model(path, algorithm="ppo", device="cpu", **kwargs)
    if source.behavior == "hold" and task.behavior in ("locomote", "follow_direction"):
        # Hold's three command inputs never varied. Do not turn random initial
        # columns or stale Adam moments into a response to the first turn or dive.
        neutralize_command_columns(model, observation_dim=model.observation_space.shape[0])
    return model


def train(
    output: Path,
    timesteps: int,
    seed: int,
    checkpoint: Path | None = None,
    *,
    task: Task = Task(),
    checkpoint_every: int = swimmer_config.CHECKPOINT_EVERY,
    on_checkpoint: Callable[[Path, int], None] | None = None,
    allow_plant_change: bool = False,
) -> Path:
    """Log every completed training episode, including those without a saved failure trace."""
    # Reject an incompatible parent before Monitor creates episodes.monitor.csv.
    archive = checkpoint.read_bytes() if checkpoint is not None else None
    if archive is not None:
        source = check_checkpoint(archive, task, training=True, allow_plant_change=allow_plant_change)
    configure_tensorboard()
    import torch
    from stable_baselines3 import PPO
    from stable_baselines3.common.monitor import Monitor

    from .swim_learning import SwimProgress, save_checkpoint
    from .swim_saturation import episode_saturation

    torch.set_num_threads(1)
    ledger = EpisodeLedger(output / "training.csv", fixed_columns=("total_decisions", "episode", "seed", "passed"))

    def record(trace):
        nonlocal completed
        completed += len(trace["actions"])
        episode = len(ledger) + 1
        relative = Path("training") / f"{episode:04d}.json"
        if not trace["passed"]:
            trace.update(training_seed=seed, episode=episode, total_decisions=completed)
            save_trace(trace, output / relative)
        if task.fin_hold:
            metrics = summarize_motion(trace)
        else:
            intervals = trace["samples"][1:]
            metrics = {
                key: value
                for key, value in trace.items()
                if isinstance(value, (int, float, str, bool)) or value is None
            }
            metrics["decisions"] = len(intervals)
            metrics.update(episode_saturation(trace, trace["actions"][: len(intervals)], intervals))
        ledger.extend(
            [
                {
                    **metrics,
                    "total_decisions": completed,
                    "episode": episode,
                    "trace": str(relative) if not trace["passed"] else None,
                }
            ]
        )
        ledger.write()

    keys: tuple[str, ...] = (
        "seed",
        "is_success",
        "first_failure",
        "first_failure_s",
        "peak_vertical_m",
        "peak_tilt_deg",
        "peak_drift_m",
    )
    if task.behavior == "follow_direction":
        # A large height change can be the goal. Keep its tracking error
        # alongside the raw displacement in the compact SB3 episode log.
        keys += (
            "target_heading_deg",
            "target_elevation_deg",
            "target_speed_m_s",
            "target_vertical_speed_m_s",
            "vertical_speed_m_s",
            "peak_vertical_error_m",
        )
    output.mkdir(parents=True, exist_ok=True)
    swimmer = task.factory(on_episode=record)
    plant = plant_fingerprint(swimmer.model, task.species)
    with Monitor(swimmer, filename=str(output / "episodes"), info_keywords=keys) as env:
        if archive is not None:
            model = _load_checked_policy(archive, source, task, env=env, seed=seed)
            parent_digest = hashlib.sha256(archive).hexdigest()
            parent_plant = model.marine_plant["sha256"]
        else:
            parent_digest = None
            parent_plant = None
            model = PPO("MlpPolicy", env, device="cpu", seed=seed, **PPO_KWARGS)
        model.marine_species = task.species
        model.marine_behavior = task.behavior
        model.marine_decision_s = swimmer.decision_dt
        # Every checkpoint of this run, and its screens, carry the plant it trains on.
        model.marine_plant = plant
        if task.behavior == "follow_direction":
            model.marine_command_schema = FOLLOW_COMMAND_SCHEMA
        before = completed = model.num_timesteps
        # Keep the settings available even if training stops before the first screen.
        atomic_write_json(
            output / "settings.json",
            {
                "seed": seed,
                "species": task.species,
                "behavior": task.behavior,
                **task.command_metadata,
                "action_names": task.actions,
                "initial_decisions": before,
                "requested_decisions": timesteps,
                "checkpoint_every": checkpoint_every,
                "parent_checkpoint_sha256": parent_digest,
                "parent_plant_sha256": parent_plant,
                "python": platform.python_version(),
                "packages": {
                    name: version(name) for name in ("mujoco", "gymnasium", "numpy", "torch", "stable-baselines3")
                },
                "ppo": {
                    "policy": model.policy_class.__name__,
                    "n_steps": model.n_steps,
                    "batch_size": model.batch_size,
                    "n_epochs": model.n_epochs,
                    "gamma": model.gamma,
                    "gae_lambda": model.gae_lambda,
                },
                "decision_s": swimmer.decision_dt,
                "timestep_s": float(swimmer.model.opt.timestep),
                "net_weight_fraction": task.net_weight_fraction,
                "plant": plant,
            },
        )
        progress = SwimProgress(
            output,
            checkpoint_every=checkpoint_every,
            on_checkpoint=on_checkpoint,
            action_names=task.actions,
            behavior=task.behavior,
        )
        model.learn(total_timesteps=timesteps, reset_num_timesteps=False, callback=progress)
        path = output / f"{task.behavior}.zip"
        save_checkpoint(model, path)
        run = {
            "seed": seed,
            "requested_decisions": timesteps,
            "trained_decisions": model.num_timesteps - before,
            "total_decisions": model.num_timesteps,
            "completed_episodes": len(ledger),
            "parent_checkpoint": str(checkpoint) if checkpoint else None,
            "checkpoint_every": checkpoint_every,
        }
        atomic_write_json(output / "training.json", run)
        progress_path = output / "progress.json"
        atomic_write_json(progress_path, {**(read_json_object(progress_path) or {}), "latest_checkpoint": path.name})
        return path


def screen_start(
    archive: bytes,
    seed: int,
    output: Path,
    *,
    task: Task,
    record_forces: bool = False,
    allow_plant_change: bool = False,
    zero_cache: ZeroCache | None = None,
) -> tuple[int, str, list[dict]]:
    configure_tensorboard()
    import torch

    torch.set_num_threads(1)
    model = _load_policy(archive, task, allow_plant_change=allow_plant_change)

    def predict(obs):
        return model.predict(obs, deterministic=True)[0]

    pairs = [evaluate_pair("policy", predict, seed, output, record_forces=record_forces, env_factory=task.factory)]
    if zero_cache is None:
        pairs.append(evaluate_pair("zero", None, seed, output, record_forces=record_forces, env_factory=task.factory))
    else:
        pairs.append(zero_cache.pair(seed, output, task=task, record_forces=record_forces))
    return model.num_timesteps, model.marine_plant["sha256"], pairs


def screen(
    path: Path,
    output: Path,
    seeds: list[int],
    workers: int,
    record_forces: bool,
    task: Task = Task(),
    *,
    allow_plant_change: bool = False,
    zero_cache: ZeroCache | None = None,
) -> dict:
    """Evaluate a frozen archive independently in each worker. Publish the screen last.

    With *zero_cache*, the neutral pairs come from earlier screens when nothing that defines them changed.
    """
    # Hash the exact bytes each worker evaluates, even if a checkpoint file is replaced later.
    archive = path.read_bytes()
    evaluate = partial(
        screen_start,
        archive,
        task=task,
        output=output / "evaluation",
        record_forces=record_forces,
        allow_plant_change=allow_plant_change,
        zero_cache=zero_cache,
    )
    if workers == 1 or len(seeds) == 1:
        results = [evaluate(seed) for seed in seeds]
    else:
        with ProcessPoolExecutor(min(workers, len(seeds)), mp_context=get_context("spawn")) as pool:
            results = list(pool.map(evaluate, seeds))
    identities = {(count, digest) for count, digest, _ in results}
    if len(identities) != 1:
        raise ValueError("Evaluation workers loaded different checkpoints")
    total_decisions, checkpoint_plant_sha256 = identities.pop()
    report = summarize_pairs([pair for _, _, pairs in results for pair in pairs])
    report.update(
        species=task.species,
        behavior=task.behavior,
        action_names=task.actions,
        seeds=seeds,
        checkpoint=str(path),
        total_decisions=total_decisions,
        record_forces=record_forces,
        checkpoint_sha256=hashlib.sha256(archive).hexdigest(),
        plant=current_plant(task.species),
        checkpoint_plant_sha256=checkpoint_plant_sha256,
        **task.command_metadata,
    )
    atomic_write_json(output / "screen.json", report, allow_nan=False)
    return report


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("species", choices=SPECIES)
    parser.add_argument("--behavior", choices=(*BEHAVIORS, "heading_pilot"), help="Defaults to hold")
    parser.add_argument("--output", type=Path, help="Fresh swimming run directory")
    parser.add_argument("--motion-dir", type=Path, help="Trace directory for the historical fin heading pilot")
    parser.add_argument("--plot-failures", action="store_true", help="Draw failed heading pilot trials")
    parser.add_argument(
        "--timesteps",
        type=int,
        help=(
            "Additional steps, rounded up to a PPO rollout. Defaults to the species TOML for Hold "
            f"and {swimmer_config.NON_HOLD_TIMESTEPS} for other swimming tasks. "
            f"The separate heading pilot defaults to {HEADING_PILOT_TIMESTEPS}. "
            "Use 0 with --checkpoint to evaluate only."
        ),
    )
    parser.add_argument("--seed", type=int, default=42, help="Training seed")
    parser.add_argument("--checkpoint", type=Path, help="Trusted swimming PPO archive to continue or screen")
    parser.add_argument(
        "--checkpoint-every",
        type=int,
        default=swimmer_config.CHECKPOINT_EVERY,
        help="Save and screen every N additional decisions, rounded up to rollouts (default %(default)s, 0 for final only)",
    )
    parser.add_argument("--eval-seeds", type=int, nargs="+", default=list(swimmer_config.EVAL_SEEDS))
    parser.add_argument("--workers", type=int, default=swimmer_config.EVAL_WORKERS, help="Parallel evaluation starts")
    parser.add_argument(
        "--record-forces",
        action=argparse.BooleanOptionalAction,
        help="Measure water forces and actuator work in evaluations (default on, off for the heading pilot)",
    )
    parser.add_argument(
        "--allow-plant-change",
        action="store_true",
        help="Continue or screen a --checkpoint whose recorded plant fingerprint differs from this checkout's",
    )
    args = parser.parse_args(argv)
    if args.behavior == "heading_pilot":
        if args.species != FIN or args.checkpoint or args.output:
            parser.error("The separate heading pilot requires the fin swimmer and uses --motion-dir")
        from examples.nanaimoteuthis_haggarti.heading_pilot import run

        if args.timesteps is None:
            args.timesteps = HEADING_PILOT_TIMESTEPS
        args.record_forces = bool(args.record_forces)
        run(args, parser)
        return
    if args.motion_dir or args.plot_failures:
        parser.error("--motion-dir and --plot-failures require --behavior heading_pilot")
    if not args.output:
        parser.error("Swimming requires --output")
    task = Task(args.species, args.behavior or "hold")
    if args.record_forces is None:
        args.record_forces = swimmer_config.RECORD_FORCES
    args.timesteps = swimmer_config.timestep_budget(task.species, task.behavior, args.timesteps)
    try:
        swimmer_config.validate_run(
            timesteps=args.timesteps,
            has_checkpoint=args.checkpoint is not None,
            checkpoint_every=args.checkpoint_every,
            seed=args.seed,
            eval_seeds=args.eval_seeds,
            workers=args.workers,
        )
        if args.checkpoint is not None:
            args.checkpoint = swimmer_config.checkpoint_file(args.checkpoint)
    except ValueError as exc:
        parser.error(str(exc))
    if args.output.exists() and any(args.output.iterdir()):
        parser.error("Choose a fresh output directory")
    evaluate = partial(
        screen,
        task=task,
        seeds=args.eval_seeds,
        workers=args.workers,
        record_forces=args.record_forces,
        allow_plant_change=args.allow_plant_change,
        # Each screen of the run reuses the neutral pairs, and so may a run that continues one.
        zero_cache=ZeroCache.for_run(args.output, args.checkpoint),
    )

    def intermediate(path: Path, decisions: int) -> None:
        result = evaluate(path, path.with_suffix(""))
        if result["total_decisions"] != decisions:
            raise ValueError("Checkpoint and training step disagree")
        task.report(args.output, intermediate=path.with_suffix(""))

    path = args.checkpoint
    progress = args.output / "progress.json"
    if args.timesteps:
        path = train(
            args.output,
            args.timesteps,
            args.seed,
            path,
            task=task,
            checkpoint_every=args.checkpoint_every,
            on_checkpoint=intermediate,
            allow_plant_change=args.allow_plant_change,
        )
        atomic_write_json(
            progress, {**(read_json_object(progress) or {}), "state": "screening", "latest_checkpoint": path.name}
        )
    # validate_run requires a supplied checkpoint when training is skipped.
    assert path is not None
    report = evaluate(path, args.output)
    summary = task.report(args.output)
    if task.behavior == "hold" and summary["selected"] is not None:
        from .swim_endurance import publish_endurance

        publish_endurance(
            args.output, task, summary["selected"], args.eval_seeds, allow_plant_change=args.allow_plant_change
        )
    if args.timesteps:
        atomic_write_json(
            progress,
            {
                **(read_json_object(progress) or {}),
                "state": "complete",
                "selected": summary["selected"],
                "passed_both": report["policy"]["passed_both"],
            },
        )
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
