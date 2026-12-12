"""Diagnostic walk, brake and restart for the anatomical Velociraptor.

Run from the repository root with
`python -m environments.velociraptor_mongoliensis.scripts.walk_stop_walk --mode switch --speed 0.2625`
or supply `--checkpoint path/to/locomote.zip --speed 1.05` with its VecNormalize sidecar beside it.

All three requests share a single episode, spawn heading and tracking history. The
scripted walk has a fixed slow gait irrespective of the request. "switch" commands
zero residuals on stop and starts the script anew on restart. "nonstop" walks
through the stop. "zero" never initiates walking. These are diagnostic controls.

The requests change at 3.5 and 6.5 s. Pelvis tracking uses the project's event
dwell test. For a response, the phase must also complete and sustain tracking
after its first second. Moving phases require forward progress and a touchdown
from each foot. The stop uses Locomote's drift, support and landing limits.
sequence_observed requires all three responses and full-horizon survival.
This probe never writes a certificate or changes the command panel.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from environments.shared.model_id import ModelId
from environments.shared.policy_loading import load_sb3_checkpoint
from environments.shared.scripts import walk_stop_walk as diagnostic
from environments.velociraptor_mongoliensis.scripts.reference_walk import ReferenceWalk

MODEL = ModelId("velociraptor_mongoliensis", "anatomical")
PHASES = diagnostic.phase_schedule(stop_s=3.5, restart_s=6.5)
Predict = diagnostic.Predict


def _controller(env, walking):
    if not walking:
        zero = np.zeros(env.action_space.shape, dtype=np.float32)
        return lambda: zero
    walker = ReferenceWalk(env)
    return lambda: walker.action(env.data, env.dt)


def run(env: Any, seed: int, speed: float, mode: str, predict: Predict | None = None) -> dict:
    return diagnostic.run(env, seed, speed, mode, predict, model=MODEL, phases=PHASES, controller=_controller)


def main(argv: list[str] | None = None) -> None:
    diagnostic.main(
        argv,
        model_id=MODEL,
        description=__doc__,
        default_speed=1.05,
        default_seed=16042,
        probe=run,
        load_sb3_checkpoint=load_sb3_checkpoint,
    )


if __name__ == "__main__":
    main()
