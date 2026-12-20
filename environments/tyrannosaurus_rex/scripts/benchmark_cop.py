"""Time T. rex Hold on the same machine before and after a reader change.

Run as a module to emit paired, fixed-command replays in microseconds of
thread CPU per control step. Warm up both environments, alternate their order
and compare motion after every step. Neither environment trains a policy.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import sys
import time
from typing import Any

import numpy as np

from environments.shared.config import build_env
from environments.shared.model_id import ModelId

REX = ModelId("tyrannosaurus_rex", "anatomical")


def _replay(env: Any, seed: int, noise: float, steps: int) -> tuple[float, bytes]:
    env.reset(seed=seed)
    commands = np.random.default_rng(seed).normal(0, noise, (steps, env.model.nu))
    motion = hashlib.sha256()
    elapsed = 0
    for i, action in enumerate(np.clip(commands, -1, 1).astype(np.float32)):
        start = time.thread_time_ns()
        _, _, done, timeout, _ = env.step(action)
        elapsed += time.thread_time_ns() - start
        motion.update(env.data.qpos.tobytes())
        motion.update(env.data.qvel.tobytes())
        motion.update(bytes((done, timeout)))
        if done or timeout:
            env.reset(seed=seed + i + 1)
    return elapsed / steps / 1000, motion.digest()


def _reader(steps: int) -> None:
    output = csv.writer(sys.stdout)
    output.writerow(("seed", "noise_sd", "enabled_us", "disabled_us", "paired_delta_us"))
    with build_env(REX, "hold") as on, build_env(REX, "hold", stance_cop_band_weight=0.0) as off:
        for env in (on, off):
            _replay(env, 3042, 0, 100)
        for noise in (0.0, 0.10, np.exp(-1.5)):
            for seed in range(3042, 3046):
                order = (on, off) if seed % 2 == 0 else (off, on)
                result = {env: _replay(env, seed, noise, steps) for env in order}
                enabled, motion = result[on]
                disabled, control = result[off]
                if control != motion:
                    raise RuntimeError(f"Pressure measurement changed motion at seed {seed} and noise {noise}")
                output.writerow((seed, noise, enabled, disabled, enabled - disabled))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=1000)
    args = parser.parse_args()
    if args.steps <= 0:
        parser.error("--steps must be positive")
    _reader(args.steps)
