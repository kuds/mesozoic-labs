"""Replay a recorded heading pilot's steering actions and disturbance at 4 ms and 1 ms, without PPO."""

import argparse
import json
from pathlib import Path

from .motion import save_trace
from .motion_plot import plot_motion
from .training import FinHeadingEnv


def replay_heading(source: dict, timestep_s: float, *, record_forces: bool = False) -> dict:
    """Pin every reset option. Replay the saved actions even when feedback would now choose differently."""
    if source.get("schema") != "swimmer-motion/v1" or source.get("task") != "heading":
        raise ValueError("Expected a swimmer heading trace")
    episodes: list[dict] = []
    env = FinHeadingEnv(
        on_episode=episodes.append, timestep_s=timestep_s, record_forces=record_forces or "forces" in source
    )
    options = source["reset_options"]
    required = {env.goal_key, env.start_key, *(key for key, _, _ in env.disturbance_options)}
    if set(options) != required or source["decision_s"] != env.decision_dt:
        raise ValueError("Replay needs all reset options and the original decision interval")
    env.reset(options=options)
    for action in source["actions"]:
        _, _, terminated, truncated, _ = env.step(action)
        if terminated or truncated:
            break
    if not episodes:
        raise ValueError("Actions ended before the episode finished. An early physics failure may not have recurred.")
    episodes[0]["source_timestep_s"] = source["timestep_s"]
    return episodes[0]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--record-forces", action="store_true", help="Measure water forces and actuator work")
    parser.add_argument("--output", type=Path, required=True, help="Destination for both traces and a comparison plot")
    args = parser.parse_args()
    if any((args.output / name).exists() for name in ("heading-4ms.json", "heading-1ms.json", "heading.png")):
        parser.error("Choose a fresh --output directory to keep the two timesteps paired")
    source = json.loads(args.trace.read_text(encoding="utf-8"))
    traces = []
    for ms in (4, 1):
        trace = replay_heading(source, ms / 1000, record_forces=args.record_forces)
        traces.append(trace)
        save_trace(trace, args.output / f"heading-{ms}ms.json")
        print(json.dumps({key: trace[key] for key in ("timestep_s", "passed", "failures")}))
    plot_motion(traces, args.output / "heading.png")


if __name__ == "__main__":
    main()
