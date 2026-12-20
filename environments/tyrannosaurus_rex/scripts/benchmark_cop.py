"""Time T. rex Hold on the same machine before and after a reader change.

Run as a module. Default: paired fixed commands, microseconds of thread CPU per
control step. --ppo: one four-environment PPO rollout and update per seed,
wall time including the optimizer but excluding evaluation, reports and I/O.
The weight-off comparison is disposable and never used to train a policy.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import sys
import time
from contextlib import closing
from pathlib import Path
from typing import Any

import numpy as np

from environments.shared.config import build_env, load_stage_config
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


def _ppo() -> None:
    from environments.shared.plant_contract import current_plant_identity
    from environments.shared.policy_loading import _ensure_sb3
    from environments.shared.species_registry import get_species_config
    from environments.shared.symmetry import pop_symmetry_config
    from environments.shared.train_base import _create_or_load_model, _prepare_alg_kwargs, create_vec_env

    species = get_species_config(REX)
    stage = load_stage_config(REX, 1)
    plant = current_plant_identity(REX)
    output = csv.writer(sys.stdout)
    output.writerow(("seed", "steps", "seconds", "steps_per_second"))
    for seed in (42, 60, 80):
        kwargs, _, _ = _prepare_alg_kwargs(stage, "ppo", 0, Path("."), False)
        kwargs.update(seed=seed, device="cpu")
        symmetry = pop_symmetry_config(kwargs)
        with closing(
            create_vec_env(species, {1: stage}, 1, 4, seed, algorithm="ppo", gamma=kwargs["gamma"], training=True)
        ) as env:
            model = _create_or_load_model(_ensure_sb3(), "ppo", kwargs, env, plant_identity=plant, symmetry=symmetry)
            steps = env.num_envs * model.n_steps
            start = time.perf_counter()
            model.learn(total_timesteps=steps)
            elapsed = time.perf_counter() - start
            output.writerow((seed, steps, elapsed, steps / elapsed))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--ppo", action="store_true")
    mode.add_argument("--steps", type=int, default=1000)
    args = parser.parse_args()
    if args.steps <= 0:
        parser.error("--steps must be positive")
    if args.ppo:
        _ppo()
    else:
        _reader(args.steps)
