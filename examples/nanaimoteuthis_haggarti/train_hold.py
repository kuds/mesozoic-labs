"""Train PPO on swimmer station keeping and screen a saved checkpoint against neutral fins."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

from .evaluate_hold import evaluate_pair, summarize_pairs
from .hold import FinHoldEnv
from .motion import save_trace


def train(output: Path, timesteps: int, seed: int, checkpoint: Path | None = None) -> Path:
    """Keep completed episode metrics and the trace of each failed training episode."""
    import torch
    from stable_baselines3 import PPO
    from stable_baselines3.common.monitor import Monitor

    torch.set_num_threads(1)
    episode = 0

    def record(trace):
        nonlocal episode
        episode += 1
        if not trace["passed"]:
            trace.update(training_seed=seed, episode=episode)
            save_trace(trace, output / "training" / f"{episode:04d}.json")

    keys = (
        "seed",
        "is_success",
        "first_failure",
        "first_failure_s",
        "peak_vertical_m",
        "peak_tilt_deg",
        "peak_drift_m",
    )
    with Monitor(FinHoldEnv(on_episode=record), filename=str(output / "episodes"), info_keywords=keys) as env:
        if checkpoint:
            model = PPO.load(checkpoint, env=env, device="cpu", seed=seed)
        else:
            model = PPO("MlpPolicy", env, device="cpu", seed=seed, n_steps=512, batch_size=64, gamma=0.995)
        before = model.num_timesteps
        model.learn(total_timesteps=timesteps, reset_num_timesteps=False)
        path = output / "hold.zip"
        model.save(path)
        run = {
            "seed": seed,
            "requested_decisions": timesteps,
            "trained_decisions": model.num_timesteps - before,
            "total_decisions": model.num_timesteps,
            "completed_episodes": episode,
            "parent_checkpoint": str(checkpoint) if checkpoint else None,
        }
        (output / "training.json").write_text(json.dumps(run, indent=2) + "\n")
        return path


def screen_start(checkpoint: Path, seed: int, output: Path) -> list[dict]:
    import torch
    from stable_baselines3 import PPO

    torch.set_num_threads(1)
    model = PPO.load(checkpoint, device="cpu")

    def predict(obs):
        return model.predict(obs, deterministic=True)[0]

    return [evaluate_pair("policy", predict, seed, output), evaluate_pair("zero", None, seed, output)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--timesteps", type=int, default=4096, help="Additional decisions, rounded up to a PPO rollout")
    parser.add_argument("--seed", type=int, default=42, help="Training seed")
    parser.add_argument("--checkpoint", type=Path, help="Trusted Hold PPO archive to continue or screen")
    parser.add_argument("--eval-seeds", type=int, nargs="+", default=[9001, 8006])
    parser.add_argument("--workers", type=int, default=1, help="Parallel evaluation starts")
    args = parser.parse_args()
    if args.timesteps < 0 or (args.timesteps == 0 and not args.checkpoint):
        parser.error("Use positive --timesteps or supply --checkpoint with --timesteps 0 for evaluation only")
    if (
        args.workers < 1
        or args.seed < 0
        or min(args.eval_seeds) < 0
        or len(set(args.eval_seeds)) != len(args.eval_seeds)
    ):
        parser.error("Use positive workers, nonnegative seeds and distinct evaluation starts")
    if args.timesteps and args.seed in args.eval_seeds:
        parser.error("Keep the training seed separate from evaluation starts")
    if args.output.exists() and any(args.output.iterdir()):
        parser.error("Choose a fresh output directory")
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.checkpoint
    if args.timesteps:
        path = train(args.output, args.timesteps, args.seed, path)
    evaluation = args.output / "evaluation"
    if args.workers == 1:
        results = [screen_start(path, seed, evaluation) for seed in args.eval_seeds]
    else:
        with ProcessPoolExecutor(args.workers, mp_context=get_context("spawn")) as pool:
            futures = [pool.submit(screen_start, path, seed, evaluation) for seed in args.eval_seeds]
            results = [job.result() for job in futures]
    report = summarize_pairs([pair for result in results for pair in result])
    report["checkpoint"] = str(path)
    description = json.dumps(report, indent=2, allow_nan=False)
    (args.output / "screen.json").write_text(description + "\n")
    print(description)


if __name__ == "__main__":
    main()
