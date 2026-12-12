"""Train PPO on a marine control task and score it, and the scripted controller, on fixed signed goals and starts."""

import argparse
import json
from collections.abc import Callable
from pathlib import Path

import numpy as np

from examples.keuppia_levante.training import TendonReachEnv
from examples.nanaimoteuthis_haggarti.motion import save_trace
from examples.nanaimoteuthis_haggarti.training import FinHeadingEnv
from examples.shared.marine_task import MarinePilotEnv

TASKS: dict[str, Callable[[], MarinePilotEnv]] = {
    "keuppia_levante": TendonReachEnv,
    "nanaimoteuthis_haggarti": FinHeadingEnv,
}
# Six signed goals: a third, two thirds and nine tenths of the task's bound, on both sides.
GOAL_FRACTIONS = (1 / 3, 2 / 3, 0.9)
# A task that perturbs its start runs each goal from five pinned starts, these fractions of its start bound.
# Without a disturbance that overrides the start, a command schedule that ignores the observed error makes the
# same move from every start, so under any one disturbance it holds a goal only from starts within twice the
# hold tolerance of each other: 1 degree on the swimmer, 10 mm on the tabletop. These starts lie 1.8 degrees
# and 11.25 mm apart, so on the swimmer such a schedule passes at most one start per goal under each evaluation
# couple (the two couples shift the bearing differently, so it can pass a different start under each: at most
# 12 of 60). On the tabletop a knock moves the animal to a new place partway through, which overrides the
# start: there the evaluation knocks, not the starts, bound such a schedule, to one knock place per goal and
# start.
START_FRACTIONS = (-0.9, -0.45, 0.0, 0.45, 0.9)


def evaluation_options(env: MarinePilotEnv) -> list[dict[str, float]]:
    """The reset options evaluate() runs, one per episode: each signed goal, from each pinned start if any,
    under each of the task's evaluation disturbances."""
    goals = [sign * fraction * env.goal_limit for fraction in GOAL_FRACTIONS for sign in (1, -1)]
    starts: list[dict[str, float]] = [{}]
    if env.start_key is not None:
        starts = [{env.start_key: fraction * env.start_limit} for fraction in START_FRACTIONS]
    return [
        {env.goal_key: goal, **start, **disturbance}
        for goal in goals
        for start in starts
        for disturbance in env.evaluation_disturbances
    ]


def evaluate(env: MarinePilotEnv, act: Callable[[np.ndarray], np.ndarray]) -> list[dict]:
    """Run one episode per evaluation option and return its final info, as JSON-ready floats and booleans."""
    rows = []
    for options in evaluation_options(env):
        obs, _ = env.reset(options=options)
        done = False
        while not done:
            obs, _, terminated, truncated, info = env.step(act(obs))
            done = terminated or truncated
        rows.append({key: value if isinstance(value, bool) else float(value) for key, value in info.items()})
    return rows


def motion_writer(directory: Path, phase: str, seed: int, *, plot_failures: bool = False) -> Callable[[dict], None]:
    """Save failed training episodes and every evaluation, numbered in the order of the report."""
    episode = 0

    def write(trace: dict) -> None:
        nonlocal episode
        episode += 1
        if phase == "training" and trace["passed"]:
            return
        trace.update(phase=phase, episode=episode, training_seed=seed)
        path = directory / phase / f"{episode:04d}.json"
        save_trace(trace, path)
        if plot_failures and not trace["passed"]:
            from examples.nanaimoteuthis_haggarti.motion_plot import plot_motion

            plot_motion([trace], path.with_suffix(".png"))

    return write


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=sorted(TASKS))
    parser.add_argument("--timesteps", type=int, default=16_384)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--motion-dir", type=Path, help="Save swimmer training failures and all evaluation traces")
    parser.add_argument("--plot-failures", action="store_true", help="Also draw a PNG per failed swimmer episode")
    parser.add_argument(
        "--record-forces", action="store_true", help="Include water forces and actuator work in swimmer evaluations"
    )
    args = parser.parse_args()
    if args.plot_failures and not args.motion_dir:
        parser.error("--plot-failures requires --motion-dir")
    if args.record_forces and not args.motion_dir:
        parser.error("--record-forces requires --motion-dir")
    if args.motion_dir and TASKS[args.task] is not FinHeadingEnv:
        parser.error("--motion-dir is available for nanaimoteuthis_haggarti only")

    if args.motion_dir:
        args.motion_dir.mkdir(parents=True, exist_ok=True)
        if any((args.motion_dir / phase).exists() for phase in ("training", "policy", "scripted", "reports")):
            parser.error("Choose a fresh --motion-dir to keep episodes from different runs separate")

    def make_env(phase: str) -> MarinePilotEnv:
        if args.motion_dir:
            writer = motion_writer(args.motion_dir, phase, args.seed, plot_failures=args.plot_failures)
            return FinHeadingEnv(on_episode=writer, record_forces=args.record_forces and phase != "training")
        return TASKS[args.task]()

    import torch
    from stable_baselines3 import PPO

    # A 64x64 MLP gains nothing from more threads, and on one thread a seed gives the same report on a machine
    # whatever its core count.
    torch.set_num_threads(1)

    model = PPO("MlpPolicy", make_env("training"), device="cpu", seed=args.seed, verbose=0)
    model.learn(args.timesteps)
    env = make_env("policy")
    scripted = make_env("scripted") if args.motion_dir else env
    report = {
        "task": args.task,
        # PPO finishes its last rollout, so it can train past the request (to a multiple of n_steps).
        "timesteps": model.num_timesteps,
        "requested_timesteps": args.timesteps,
        "seed": args.seed,
        "policy": evaluate(env, lambda obs: model.predict(obs, deterministic=True)[0]),
        "scripted": evaluate(scripted, lambda obs: scripted.scripted_action()),
    }
    for name in ("policy", "scripted"):
        report[f"{name}_successes"] = sum(row["is_success"] for row in report[name])
    if args.motion_dir:
        from examples.nanaimoteuthis_haggarti.report import build_report

        roots = [
            args.motion_dir / phase
            for phase in ("training", "policy", "scripted")
            if (args.motion_dir / phase).exists()
        ]
        build_report(roots, args.motion_dir / "reports", plot=False)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
