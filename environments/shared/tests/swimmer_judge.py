"""Keep the frozen swimmer study's path changes and bare imports in a fresh interpreter."""

import multiprocessing
import sys
from concurrent.futures import ProcessPoolExecutor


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
    """Run three decisions with the study's hold controller and independent episode loop."""
    swimmer = recheck.Swimmer(dt, "hold", seed)
    key = ("operational", recheck.NET_WEIGHT_FRACTION, dt)
    recheck.harness._P[key] = swimmer
    controller = recheck.STUDY / "controllers" / (recheck.CONTROLLERS["hold"] + ".json")
    row = recheck.harness.episode(*key[:2], str(controller), seed, T=0.3, dt=dt, keep=True)
    return swimmer, row
