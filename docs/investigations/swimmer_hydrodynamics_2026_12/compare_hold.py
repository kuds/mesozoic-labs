"""Independent local PPO pilots. No production checkpoints or validation outputs."""

import argparse
import csv
import json
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import partial
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from environments.shared.hold_timing import SWIM_OPERATING_S, SWIM_TIMESTEPS_MS
from environments.shared.swimmer_config import EVAL_SEEDS, FIN, SPECIES
from examples.keuppia_levante.validate_jet import NormalizedLift, single_nozzle
from examples.nanaimoteuthis_haggarti.evaluate_hold import evaluate_pair
from examples.nanaimoteuthis_haggarti.hold import FinHoldEnv
from examples.nanaimoteuthis_haggarti.motion_metrics import summarize_motion
from examples.shared.swim_report import _episode
from examples.shared.train_marine import PPO_KWARGS, Task

VARIANTS = {"normalized": SPECIES[1], "nozzle": SPECIES[1], "native": SPECIES[1], "phase": FIN, "held": FIN}
SEEDS = (101, 102, 103)
BUDGET = 8 * PPO_KWARGS["n_steps"]


class HeldAngles(FinHoldEnv):
    """Constant-angle hold as a local control. Only the first target drives this decision."""

    def reset(self, **kwargs):
        start = super().reset(**kwargs)
        if self.motion is not None:
            # As in the original study each saved angle covers the whole interval.
            self.motion.report.pop("target_timing")
        return start

    def _advance(self, targets):
        return super()._advance(np.broadcast_to(targets[0], targets.shape))


def environment(variant, *, timestep_s=SWIM_OPERATING_S, on_episode=None, record_forces=False):
    factory = HeldAngles if variant == "held" else Task(VARIANTS[variant]).factory
    env = factory(timestep_s=timestep_s, on_episode=on_episode, record_forces=record_forces)
    if variant == "normalized":
        env.solver = NormalizedLift(env.model, record_forces=record_forces)
    elif variant == "nozzle":
        single_nozzle(env.model)
    return env


def train(variant, seed):
    import torch
    from stable_baselines3 import PPO

    torch.set_num_threads(1)
    faults = 0

    def record(state, _globals):
        nonlocal faults
        faults += sum(int(info["physics_failure"]) for info in state["infos"])
        return True

    with environment(variant) as env:
        model = PPO("MlpPolicy", env, device="cpu", seed=seed, **PPO_KWARGS)
        model.learn(total_timesteps=BUDGET, reset_num_timesteps=False, callback=record)
        if model.num_timesteps != BUDGET:
            raise RuntimeError("Unexpected PPO budget")
    return model, faults


def compare(variant, seed):
    species = VARIANTS[variant]
    kind = "zero" if seed is None else "policy"
    model, faults = (None, 0) if seed is None else train(variant, seed)
    predict = None if model is None else lambda obs: model.predict(obs, deterministic=True)[0]
    rows = []
    with TemporaryDirectory() as folder:
        for start in EVAL_SEEDS:
            pair = evaluate_pair(
                kind, predict, start, Path(folder), record_forces=True, env_factory=partial(environment, variant)
            )
            for ms in SWIM_TIMESTEPS_MS:
                trial = pair[f"{ms}ms"]
                path = Path(folder) / f"{kind}-{start}-{ms}ms.json"
                trace = json.loads(path.read_text(encoding="utf-8"))
                identity = dict(species=species, behavior="hold", seed=start, timestep_s=ms / 1000, phase=kind)
                metrics = summarize_motion(trace) if species == FIN else _episode(trace, trial, identity, path)
                rows.append(
                    dict(
                        species=species,
                        variant=variant,
                        controller=kind,
                        training_seed=seed,
                        training_decisions=BUDGET if seed is not None else 0,
                        training_faults=faults,
                        reset_seed=start,
                        timestep_ms=ms,
                        passed_both=pair["passed_both"],
                        positive_actuator_power_W=metrics.get("positive_actuator_power_W"),
                        **{
                            key: trial[key]
                            for key in (
                                "decisions",
                                "is_success",
                                "physics_failure",
                                "first_failure",
                                "first_failure_s",
                                "peak_vertical_m",
                                "peak_drift_m",
                                "peak_tilt_deg",
                                "return",
                            )
                        },
                    )
                )
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    results = {}
    jobs = [(variant, seed) for seed in (None, *SEEDS) for variant in VARIANTS]
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context("spawn")) as pool:
        pending = {pool.submit(compare, *job): job for job in jobs}
        for future in as_completed(pending):
            job = pending[future]
            results[job] = future.result()
            print(f"{len(results)}/{len(jobs)} complete: {job}", file=sys.stderr, flush=True)
    writer = csv.DictWriter(sys.stdout, fieldnames=list(results[jobs[0]][0]), lineterminator="\n")
    writer.writeheader()
    for job in jobs:
        writer.writerows(results[job])


if __name__ == "__main__":
    main()
