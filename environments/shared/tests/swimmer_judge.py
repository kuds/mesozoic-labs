"""Keep the frozen swimmer study's path changes and bare imports in a fresh interpreter."""

import multiprocessing
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np


def _with_judge(check, args):
    from docs.investigations.swimmer_hydrodynamics_2026_12 import recheck, replay_targets

    check(recheck, replay_targets, *args)


def check_with_judge(check, *args):
    """Spawn even on Linux so a module already called 'harness' cannot replace the judge."""
    path = sys.path.copy()
    modules = set(sys.modules)
    with ProcessPoolExecutor(max_workers=1, mp_context=multiprocessing.get_context("spawn")) as pool:
        pool.submit(_with_judge, check, args).result()
    assert sys.path == path
    study_modules = {"harness", "hold_core", "full_am", "added_mass_exact", "added_mass_lagged"}
    assert not study_modules.intersection(sys.modules.keys() - modules)


def short_hold(recheck, seed, dt):
    """Run three decisions with the study's hold controller and independent episode loop.

    The harness counts a step as saturated from 1,800 N m, the limit of every servo in its study.
    ``limit_share`` repeats that count with each servo's own limit.
    """
    swimmer = recheck.Swimmer(dt, "hold", seed)
    step, limits, at_limit = swimmer._step, swimmer.m.actuator_forcerange[:, 1], []

    def counted(data):
        step(data)
        at_limit.append(bool(np.any(np.abs(data.actuator_force) >= limits - 1e-6)))

    swimmer._step = counted
    key = ("operational", recheck.NET_WEIGHT_FRACTION, dt)
    recheck.harness._P[key] = swimmer
    controller = recheck.STUDY / "controllers" / (recheck.CONTROLLERS["hold"] + ".json")
    row = recheck.harness.episode(*key[:2], str(controller), seed, T=0.3, dt=dt, keep=True)
    row["limit_share"] = float(np.mean(at_limit))
    return swimmer, row
