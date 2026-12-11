"""The real replay worker in a real child process, over a real species configuration (needs SB3).

The child (:mod:`~environments.shared.reporting.replay_worker`) imports the
package from the parent's checkout, rebuilds the species configuration from
the request and runs the in-process recorder, which loads SB3 before it looks
for a checkpoint; so this runs in the CI job that installs SB3
(``test-sb3``).  ``test_replay_isolation.py`` covers the parent's handling of
every outcome, and the worker module itself in-process, without SB3.
"""

from __future__ import annotations

import os
import sys

import pytest

from environments.shared.model_id import ModelId
from environments.shared.reporting.media_runtime import run_replay_worker

VELOCIRAPTOR_MONGOLIENSIS = ModelId("velociraptor_mongoliensis", "anatomical")


@pytest.mark.skipif(sys.platform != "linux", reason="the real worker's import check runs on the CI platform")
def test_the_real_worker_runs_in_a_child_and_reports_a_stage_with_nothing_to_replay(tmp_path):
    """The real :mod:`~environments.shared.reporting.replay_worker` in a real child: it imports the package from the
    parent's checkout, rebuilds the species configuration, and records nothing for a stage with no checkpoint (each
    replay is skipped with a warning), which it reports as finished with those warnings."""
    pytest.importorskip("stable_baselines3")
    from environments.shared.species_registry import get_species_config

    species_cfg = get_species_config(VELOCIRAPTOR_MONGOLIENSIS)
    stage_dir = tmp_path / "01_hold"
    (stage_dir / "models").mkdir(parents=True)
    request = {
        "model_id": (VELOCIRAPTOR_MONGOLIENSIS.species, VELOCIRAPTOR_MONGOLIENSIS.embodiment),
        "env_class": (species_cfg.env_class.__module__, species_cfg.env_class.__qualname__),
        "stage_config": {"env_kwargs": {}},
        "stage": 1,
        "algorithm": "ppo",
        "stage_dir": str(stage_dir),
        "model_dir": str(stage_dir / "models"),
        "seed": 42,
        "allow_legacy_plant": False,
    }
    out = tmp_path / "replays"
    out.mkdir()
    env = dict(os.environ)
    try:
        outcome = run_replay_worker(request, replays_out=out, timeout_s=600)
    finally:
        os.environ.clear()
        os.environ.update(env)
    assert outcome["status"] == "warned" and outcome["returncode"] == 0, outcome
    assert outcome["files"] == [] and outcome["warnings"] >= 1
    assert "selected-checkpoint replay skipped" in outcome["first_warning"]
