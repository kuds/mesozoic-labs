"""Diagnostic walk, brake and restart for the anatomical Allosaurus.

After 6.15 s, just before the reference's next touchdown, request a 4 s stop
then restart. All phases share one episode and tracking history. Switch mode
starts a new inverse dynamics reference at each boundary, using its balance
mode while stopped. Nonstop and zero ignore the requests. The scripted walk
is straight at about 0.345 m/s irrespective of the request. Checkpoint mode
uses the policy's own normalization. This probe issues no certificate.
"""

from __future__ import annotations

from typing import Any

from environments.allosaurus_fragilis.scripts.reference_walk import ReferenceWalk
from environments.shared.model_id import ModelId
from environments.shared.policy_loading import load_sb3_checkpoint
from environments.shared.scripts import walk_stop_walk as diagnostic

MODEL = ModelId("allosaurus_fragilis", "anatomical")
PHASES = diagnostic.phase_schedule(stop_s=6.15, restart_s=10.15)


def _controller(env, walking):
    walker = ReferenceWalk(env.model, env.data, walking=walking)
    return lambda: walker.action(env.data)


def run(env: Any, seed: int, speed: float, mode: str, predict: diagnostic.Predict | None = None) -> dict:
    return diagnostic.run(env, seed, speed, mode, predict, model=MODEL, phases=PHASES, controller=_controller)


def main(argv: list[str] | None = None) -> None:
    diagnostic.main(
        argv,
        model_id=MODEL,
        description=__doc__,
        default_speed=0.345,
        default_seed=57241,
        probe=run,
        load_sb3_checkpoint=load_sb3_checkpoint,
    )


if __name__ == "__main__":
    main()
