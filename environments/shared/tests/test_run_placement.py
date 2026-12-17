"""Moving a bundle preserves its recorded identity and cannot grant eligibility."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from environments.shared.model_id import ModelId
from environments.shared.reporting.run_index import build_run_index
from environments.shared.result_bundle import ResultBundleError, validate_result_bundle
from environments.shared.run_exclusions import excluded_run_reason
from environments.shared.run_tree import (
    CERTIFY,
    QUICK_TEST,
    SCREEN,
    refuse_uncertified_trunk,
    run_kind_of,
    run_placement_error,
    run_tree_name,
)
from environments.shared.stage_manifest import stage_dirname

from .result_bundle_helpers import VELOCIRAPTOR_MONGOLIENSIS as MODEL
from .result_bundle_helpers import _complete_bundle
from .test_publish_cell import _initialize_run

pytestmark = pytest.mark.usefixtures("stable_provenance")


@pytest.mark.parametrize("kind", [SCREEN, QUICK_TEST])
def test_copying_a_run_preserves_the_kind_and_blocks_reuse(tmp_path: Path, kind: str) -> None:
    model_dir = MODEL.path(tmp_path / "logs")
    source = model_dir / run_tree_name("ppo", run_kind=kind) / "20261201_000000"
    paths, _, _ = _complete_bundle(
        source, algorithm="PPO", backend="stable-baselines3", dirname=lambda ref: stage_dirname(MODEL, ref)
    )
    assert json.loads(paths["summary"].read_text())["provenance"]["run_kind"] == kind
    assert run_placement_error(source) is None
    detached = shutil.copytree(source, tmp_path / "download")
    assert run_kind_of(detached) == kind
    assert validate_result_bundle(detached)["status"] == "canonical-valid"
    copy = shutil.copytree(detached, model_dir / "ppo" / source.name)
    assert run_kind_of(copy) == kind
    problem = run_placement_error(copy)
    assert problem and kind in problem and "ppo" in problem
    assert excluded_run_reason(copy) == problem
    index = build_run_index(copy)
    assert index["summary"]["excluded"] == problem
    assert problem in index["warnings"]
    with pytest.raises(ValueError, match="certification run"):
        refuse_uncertified_trunk(copy.name, log_dir=copy.parent, run_dir=copy.parent / "new")


@pytest.mark.parametrize("tree", ["ppo", "sac"])
def test_misplaced_model_and_algorithm_are_named_and_reentry_is_read_only(tmp_path: Path, tree: str) -> None:
    source = MODEL.path(tmp_path) / "ppo" / "20261201_000000"
    _initialize_run(source, MODEL)
    other = ModelId("tyrannosaurus_rex", "anatomical")
    target = shutil.copytree(source, other.path(tmp_path) / tree / source.name)
    problem = run_placement_error(target)
    assert problem and str(other) in problem and str(MODEL) in problem
    if tree == "sac":
        assert "PPO" in problem and "sac" in problem
    assert run_placement_error(target, other) == problem
    before = (target / "provenance.json").read_bytes()
    with pytest.raises(ResultBundleError, match="placement"):
        _initialize_run(target, MODEL)
    assert (target / "provenance.json").read_bytes() == before


def test_historical_runs_still_use_their_tree_and_detached_promotion_needs_a_source(tmp_path: Path) -> None:
    source = MODEL.path(tmp_path) / "ppo" / "20260331_000000"
    source.mkdir(parents=True)
    (source / "provenance.json").write_text(json.dumps(MODEL.record()))
    assert run_kind_of(source) == CERTIFY
    assert run_placement_error(source, require_known_kind=True) is None
    detached = shutil.copytree(source, tmp_path / "download")
    assert run_placement_error(detached) is None
    assert "Verify the original" in str(run_placement_error(detached, require_known_kind=True))
