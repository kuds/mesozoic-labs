"""Train PPO on a marine control task and score it, and the scripted controller, on fixed signed goals and starts."""

import argparse
import json
from collections.abc import Callable

import numpy as np

from examples.keuppia_levante.training import TendonReachEnv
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
# hold tolerance of each other: 2 degrees on the swimmer, 10 mm on the tabletop. These starts lie 3.6 degrees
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=sorted(TASKS))
    parser.add_argument("--timesteps", type=int, default=16_384)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    import torch
    from stable_baselines3 import PPO

    # A 64x64 MLP gains nothing from more threads, and on one thread a seed gives the same report on a machine
    # whatever its core count.
    torch.set_num_threads(1)

    model = PPO("MlpPolicy", TASKS[args.task](), device="cpu", seed=args.seed, verbose=0)
    model.learn(args.timesteps)
    env = TASKS[args.task]()
    report = {
        "task": args.task,
        # PPO finishes its last rollout, so it can train past the request (to a multiple of n_steps).
        "timesteps": model.num_timesteps,
        "requested_timesteps": args.timesteps,
        "seed": args.seed,
        "policy": evaluate(env, lambda obs: model.predict(obs, deterministic=True)[0]),
        "scripted": evaluate(env, lambda obs: env.scripted_action()),
    }
    for name in ("policy", "scripted"):
        report[f"{name}_successes"] = sum(row["is_success"] for row in report[name])
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
