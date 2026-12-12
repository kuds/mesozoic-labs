"""Train PPO on swimmer station keeping and screen saved checkpoints against neutral fins."""

import argparse
import hashlib
import io
import json
import platform
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from importlib.metadata import version
from multiprocessing import get_context
from pathlib import Path

from environments.shared.episode_ledger import EpisodeLedger
from environments.shared.file_io import atomic_write_json, read_json_object

from .evaluate_hold import evaluate_pair, summarize_pairs
from .hold import FinHoldEnv
from .motion import save_trace
from .motion_metrics import summarize_motion
from .physics import NET_WEIGHT_FRACTION

CHECKPOINT_EVERY = 65_536


def train(
    output: Path,
    timesteps: int,
    seed: int,
    checkpoint: Path | None = None,
    *,
    checkpoint_every: int = CHECKPOINT_EVERY,
    on_checkpoint: Callable[[Path, int], None] | None = None,
) -> Path:
    """Log every completed training episode, including those without a saved failure trace."""
    import torch
    from stable_baselines3 import PPO
    from stable_baselines3.common.monitor import Monitor

    from .learning import HoldProgress, save_checkpoint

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
        ledger.extend(
            [
                {
                    **summarize_motion(trace),
                    "total_decisions": completed,
                    "episode": episode,
                    "trace": str(relative) if not trace["passed"] else None,
                }
            ]
        )
        ledger.write()

    keys = (
        "seed",
        "is_success",
        "first_failure",
        "first_failure_s",
        "peak_vertical_m",
        "peak_tilt_deg",
        "peak_drift_m",
    )
    swimmer = FinHoldEnv(on_episode=record)
    with Monitor(swimmer, filename=str(output / "episodes"), info_keywords=keys) as env:
        if checkpoint:
            archive = checkpoint.read_bytes()
            model = PPO.load(io.BytesIO(archive), env=env, device="cpu", seed=seed)
            parent_digest = hashlib.sha256(archive).hexdigest()
        else:
            parent_digest = None
            model = PPO("MlpPolicy", env, device="cpu", seed=seed, n_steps=512, batch_size=64, gamma=0.995)
        before = completed = model.num_timesteps
        # Keep the settings available even if training stops before the first screen.
        atomic_write_json(
            output / "settings.json",
            {
                "seed": seed,
                "initial_decisions": before,
                "requested_decisions": timesteps,
                "checkpoint_every": checkpoint_every,
                "parent_checkpoint_sha256": parent_digest,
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
                "decision_s": FinHoldEnv.decision_dt,
                "timestep_s": float(swimmer.model.opt.timestep),
                "net_weight_fraction": NET_WEIGHT_FRACTION,
            },
        )
        progress = HoldProgress(output, checkpoint_every=checkpoint_every, on_checkpoint=on_checkpoint)
        model.learn(total_timesteps=timesteps, reset_num_timesteps=False, callback=progress)
        path = output / "hold.zip"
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


def screen_start(archive: bytes, seed: int, output: Path, *, record_forces: bool = False) -> tuple[int, list[dict]]:
    import torch
    from stable_baselines3 import PPO

    torch.set_num_threads(1)
    model = PPO.load(io.BytesIO(archive), device="cpu")

    def predict(obs):
        return model.predict(obs, deterministic=True)[0]

    pairs = [evaluate_pair(kind, predict, seed, output, record_forces=record_forces) for kind in ("policy", "zero")]
    return model.num_timesteps, pairs


def screen(path: Path, output: Path, seeds: list[int], workers: int, record_forces: bool) -> dict:
    """Evaluate a frozen archive independently in each worker. Publish the screen last."""
    # Hash the exact bytes each worker evaluates, even if a checkpoint file is replaced later.
    archive = path.read_bytes()
    evaluate = partial(screen_start, archive, output=output / "evaluation", record_forces=record_forces)
    if workers == 1:
        results = [evaluate(seed) for seed in seeds]
    else:
        with ProcessPoolExecutor(min(workers, len(seeds)), mp_context=get_context("spawn")) as pool:
            results = list(pool.map(evaluate, seeds))
    counts = {count for count, _ in results}
    if len(counts) != 1:
        raise ValueError("Evaluation workers loaded different checkpoints")
    report = summarize_pairs([pair for _, pairs in results for pair in pairs])
    report.update(
        checkpoint=str(path),
        total_decisions=counts.pop(),
        record_forces=record_forces,
        checkpoint_sha256=hashlib.sha256(archive).hexdigest(),
    )
    atomic_write_json(output / "screen.json", report, allow_nan=False)
    return report


def main() -> None:
    from .report import build_report, plot_progress

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--timesteps", type=int, default=4096, help="Additional decisions, rounded up to a PPO rollout")
    parser.add_argument("--seed", type=int, default=42, help="Training seed")
    parser.add_argument("--checkpoint", type=Path, help="Trusted Hold PPO archive to continue or screen")
    parser.add_argument(
        "--checkpoint-every",
        type=int,
        default=CHECKPOINT_EVERY,
        help="Save and screen every N additional decisions, rounded up to rollouts (0 for final only)",
    )
    parser.add_argument("--eval-seeds", type=int, nargs="+", default=[9001, 8006])
    parser.add_argument("--workers", type=int, default=1, help="Parallel evaluation starts")
    parser.add_argument(
        "--record-forces", action="store_true", help="Measure water forces and actuator work in evaluations"
    )
    args = parser.parse_args()
    if args.timesteps < 0 or (args.timesteps == 0 and not args.checkpoint):
        parser.error("Use positive --timesteps or supply --checkpoint with --timesteps 0 for evaluation only")
    if args.checkpoint_every < 0:
        parser.error("--checkpoint-every must be nonnegative")
    if (
        args.workers < 1
        or args.seed < 0
        or min(args.eval_seeds) < 0
        or len(set(args.eval_seeds)) != len(args.eval_seeds)
    ):
        parser.error("Use positive workers, nonnegative seeds and distinct evaluation starts")
    if args.timesteps and args.seed in args.eval_seeds:
        parser.error("Keep the training seed separate from evaluation starts")
    if args.checkpoint and not args.checkpoint.is_file():
        args.checkpoint = Path(str(args.checkpoint) + ".zip")
        if not args.checkpoint.is_file():
            parser.error("Could not find the requested checkpoint")
    if args.output.exists() and any(args.output.iterdir()):
        parser.error("Choose a fresh output directory")
    args.output.mkdir(parents=True, exist_ok=True)
    evaluate = partial(screen, seeds=args.eval_seeds, workers=args.workers, record_forces=args.record_forces)
    reports = args.output / "reports"

    def intermediate(path: Path, decisions: int) -> None:
        result = evaluate(path, path.with_suffix(""))
        if result["total_decisions"] != decisions:
            raise ValueError("Checkpoint and training step disagree")
        plot_progress(args.output, path.with_suffix(""), reports)

    path = args.checkpoint
    progress = args.output / "progress.json"
    if args.timesteps:
        path = train(
            args.output,
            args.timesteps,
            args.seed,
            path,
            checkpoint_every=args.checkpoint_every,
            on_checkpoint=intermediate,
        )
        atomic_write_json(
            progress, {**(read_json_object(progress) or {}), "state": "screening", "latest_checkpoint": path.name}
        )
    report = evaluate(path, args.output)
    summary = build_report([args.output], reports)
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
