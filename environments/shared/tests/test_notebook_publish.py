"""``notebook_publish.publish_run``: the SB3 notebook's publish cell (section 6, ``PUBLISH_RUN``), called directly.

The cell is one call of the function, handed the session's chain and the helpers cell's ``chain_results``,
``write_training_summary`` and ``save_run_bundle``; the cell itself is executed over every model and run tree in
``test_publish_cell.py``, whose fixtures build the runs here too. Here the function gets those helpers (the helpers
cell's real ones, from ``test_publish_cell._namespace``), wrapped or replaced where a test needs to see or stop a
write, and a species entry of the test's own where the control step is the point.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from environments.shared.notebook_publish import publish_run
from environments.shared.result_bundle import ResultBundleError, read_bundle_status, validate_result_bundle
from environments.shared.stage_manifest import stage_dirname

from .test_publish_cell import (
    TYRANNOSAURUS_REX,
    VELOCIRAPTOR_MONGOLIENSIS,
    _files,
    _judged_run,
    _namespace,
    _run_dir,
    _trunked_run,
)

#: Host Git and package state stay out of the bundles (conftest.stable_provenance): a dirty checkout is refused.
pytestmark = pytest.mark.usefixtures("stable_provenance")


def _refuse_to_write(*args: Any, **kwargs: Any) -> None:
    raise AssertionError("nothing is written on this path")


def _publish(namespace: dict[str, Any], **overrides: Any) -> dict[str, Any] | None:
    """``publish_run`` as the publish cell calls it, from what the sections above it bound in *namespace*."""
    run_dir = overrides.pop("run_dir", namespace["RUN_DIR"])
    arguments: dict[str, Any] = {
        "model_id": namespace["MODEL_ID"],
        "manifest": namespace["MANIFEST"],
        "chain": namespace["CHAIN"],
        "target": namespace["TARGET_NODE"],
        "behavior": namespace["BEHAVIOR"],
        "species_cfg": namespace["SPECIES_CFG"],
        "stage_configs": namespace["STAGE_CONFIGS"],
        "node_results": namespace["NODE_RESULTS"],
        "chain_results": namespace["chain_results"],
        "write_training_summary": namespace["write_training_summary"],
        "save_run_bundle": namespace["save_run_bundle"],
    }
    arguments.update(overrides)
    return publish_run(run_dir, **arguments)


def _stance_run(tmp_path: Path) -> dict[str, Any]:
    run_dir = _run_dir(tmp_path, VELOCIRAPTOR_MONGOLIENSIS)
    return _namespace(
        run_dir, VELOCIRAPTOR_MONGOLIENSIS, "stance", _judged_run(run_dir, VELOCIRAPTOR_MONGOLIENSIS, (1,))
    )


# ---------------------------------------------------------------------------------------------- already published
def test_an_already_published_run_is_printed_and_skipped_with_nothing_written_or_called(tmp_path, capsys):
    """The maintainer's answer of 2026-11-30: a complete run is no error. One line is printed, the helpers are never
    called, the session's results stay, nothing is written and nothing is raised, so Run all goes on."""
    namespace = _stance_run(tmp_path)
    _publish(namespace)
    run_dir = namespace["RUN_DIR"]
    assert read_bundle_status(run_dir) == "complete"
    before = _files(tmp_path)
    capsys.readouterr()
    session = {"stance": {"left": "by the session"}}
    namespace["NODE_RESULTS"].clear()
    namespace["NODE_RESULTS"].update(session)
    assert (
        _publish(
            namespace,
            chain_results=_refuse_to_write,
            write_training_summary=_refuse_to_write,
            save_run_bundle=_refuse_to_write,
        )
        is None
    )
    [line] = capsys.readouterr().out.splitlines()
    assert line == (
        "Run '20261121_175147' is already published: its result bundle is complete, and a complete bundle is "
        "immutable, so this cell has nothing to write and has written nothing; Run all goes on. Set PUBLISH_RUN = "
        "False. A seed replicate that certified after the run was published is counted by a "
        "hand-typed save_run_bundle(chain_results(), model_id=MODEL_ID) once the chain loop (section 6) has "
        "re-entered the run, in a session run up to the chain loop rather than Run all, which ends in section 9's "
        "auto-disconnect: the writer regenerates a complete bundle when its replication record is the only change "
        "(docs/RESULT_BUNDLES.md)."
    )
    assert namespace["NODE_RESULTS"] == session and _files(tmp_path) == before


def test_an_unreadable_manifest_is_still_raised(tmp_path):
    namespace = _stance_run(tmp_path)
    (namespace["RUN_DIR"] / "artifact_manifest.json").write_text("{not json", encoding="utf-8")
    with pytest.raises(ResultBundleError, match="cannot read artifact manifest"):
        _publish(namespace, write_training_summary=_refuse_to_write, save_run_bundle=_refuse_to_write)


# ---------------------------------------------------------------------------------------------- the writes
def test_it_writes_the_summary_then_the_bundle_with_the_helpers_it_is_given_and_returns_the_check(tmp_path):
    namespace = _stance_run(tmp_path)
    run_dir = namespace["RUN_DIR"]
    calls: list[tuple[str, Any]] = []

    def write_training_summary(directory, results):
        calls.append(("summary", directory, [result["stage"] for result in results]))
        namespace["write_training_summary"](directory, results)

    def save_run_bundle(results, *, model_id):
        calls.append(("bundle", model_id, [result["stage"] for result in results]))
        return namespace["save_run_bundle"](results, model_id=model_id)

    report = _publish(
        namespace,
        run_dir=str(run_dir),
        write_training_summary=write_training_summary,
        save_run_bundle=save_run_bundle,
    )
    assert calls == [("summary", str(run_dir), [1]), ("bundle", VELOCIRAPTOR_MONGOLIENSIS, [1])]
    assert report == validate_result_bundle(run_dir, require_complete=False)
    assert report is not None and report["manifest_status"] == "complete"
    verdict = json.loads((run_dir / stage_dirname(VELOCIRAPTOR_MONGOLIENSIS, 1) / "gate_verdict.json").read_text())
    assert set(namespace["NODE_RESULTS"]) == {"stance"}
    assert namespace["NODE_RESULTS"]["stance"] == {**verdict["stage_result"], "sim_dt": pytest.approx(0.01)}


@pytest.mark.parametrize("summary_before", [None, b"the summary an earlier write left\n"])
def test_a_refused_bundle_write_puts_the_summary_and_the_session_results_back(tmp_path, summary_before):
    namespace = _stance_run(tmp_path)
    run_dir = namespace["RUN_DIR"]
    summary = run_dir / "training_summary.txt"
    if summary_before is not None:
        summary.write_bytes(summary_before)
    namespace["NODE_RESULTS"]["locomotion"] = {"left": "by the session"}

    def save_run_bundle(results, *, model_id):
        assert summary.is_file(), "the summary is written ahead of the bundle"
        raise ResultBundleError("refused by the writer")

    with pytest.raises(ResultBundleError, match="refused by the writer"):
        _publish(namespace, save_run_bundle=save_run_bundle)
    assert (summary.read_bytes() if summary.is_file() else None) == summary_before
    assert namespace["NODE_RESULTS"] == {"locomotion": {"left": "by the session"}}


@pytest.mark.parametrize("recorded", [None, 0.01])
def test_the_control_step_comes_from_a_bare_env_of_the_nodes_task_closed_after_use(tmp_path, recorded):
    """The function builds the node's environment from the species entry and the stage's ``env_kwargs`` it is given,
    reads ``dt`` and closes it, even when the verdict records a ``sim_dt``; one written before ``sim_dt`` was persisted
    records none, and the 0.01 s fallback is half the Compsognathus pair's real step."""
    namespace = _stance_run(tmp_path)
    verdict_path = namespace["RUN_DIR"] / stage_dirname(VELOCIRAPTOR_MONGOLIENSIS, 1) / "gate_verdict.json"
    verdict = json.loads(verdict_path.read_text())
    verdict["stage_result"].pop("sim_dt", None)
    if recorded is not None:
        verdict["stage_result"]["sim_dt"] = recorded
    verdict_path.write_text(json.dumps(verdict))
    built: list[dict[str, Any]] = []

    class Env:
        dt = 0.125

        def __init__(self, **kwargs):
            built.append({**kwargs, "closed": False})

        def close(self):
            built[-1]["closed"] = True

    stage_configs = {1: {"env_kwargs": {"frame_skip": 7}}}
    _publish(namespace, species_cfg=SimpleNamespace(env_class=Env), stage_configs=stage_configs)
    assert built == [{"frame_skip": 7, "closed": True}]
    assert namespace["NODE_RESULTS"]["stance"]["sim_dt"] == 0.125


# ---------------------------------------------------------------------------------------------- refusals
def _retargeted(tmp_path: Path) -> dict[str, Any]:
    run_dir = _run_dir(tmp_path, VELOCIRAPTOR_MONGOLIENSIS)
    configs = _judged_run(run_dir, VELOCIRAPTOR_MONGOLIENSIS, (1, 2), failed=(2,))
    _publish(_namespace(run_dir, VELOCIRAPTOR_MONGOLIENSIS, "walk", configs))
    return _namespace(run_dir, VELOCIRAPTOR_MONGOLIENSIS, "stance", configs)


def _empty(tmp_path: Path) -> dict[str, Any]:
    run_dir = _run_dir(tmp_path, TYRANNOSAURUS_REX, run_id="20261127_003139")
    (run_dir / "provenance.json").write_text("{}", encoding="utf-8")
    return _namespace(run_dir, TYRANNOSAURUS_REX, "stance", {})


def _unjudged_target(tmp_path: Path) -> dict[str, Any]:
    run_dir = _run_dir(tmp_path, VELOCIRAPTOR_MONGOLIENSIS)
    return _namespace(run_dir, VELOCIRAPTOR_MONGOLIENSIS, "walk", _judged_run(run_dir, VELOCIRAPTOR_MONGOLIENSIS, (1,)))


def _left_out(tmp_path: Path) -> dict[str, Any]:
    run_dir = _run_dir(tmp_path, VELOCIRAPTOR_MONGOLIENSIS)
    configs = _judged_run(run_dir, VELOCIRAPTOR_MONGOLIENSIS, (1, 2), failed=(1,))
    return _namespace(run_dir, VELOCIRAPTOR_MONGOLIENSIS, "walk", configs)


def _moved_pair(tmp_path: Path) -> dict[str, Any]:
    namespace = _stance_run(tmp_path)
    models = namespace["RUN_DIR"] / stage_dirname(VELOCIRAPTOR_MONGOLIENSIS, 1) / "models"
    for suffix in (".zip", "_vecnorm.pkl"):
        (models / f"robust_best_model{suffix}").write_bytes(b"written after the verdict" + suffix.encode())
    return namespace


@pytest.mark.parametrize(
    ("build", "message"),
    [
        (_retargeted, r"records the target deliverable 'locomotion', and BEHAVIOR='stance' resolves to 'stance'"),
        (_empty, r"holds no node of tyrannosaurus_rex anatomical"),
        (_unjudged_target, r"'locomotion' is not judged in run '20261121_175147'"),
        (_left_out, r"it lies below 'stance', whose verdict FAILED, where the chain loop stops"),
        (_moved_pair, r"'stance' passed its gate in run '20261121_175147' on the pair 'models/best_model.zip'"),
    ],
    ids=["retarget", "no node", "unjudged target", "left out", "moved pair"],
)
def test_every_refusal_comes_before_any_write_or_helper_call(tmp_path, build, message):
    namespace = build(tmp_path)
    before = _files(tmp_path)
    namespace["NODE_RESULTS"]["stance"] = {"left": "by the session"}
    with pytest.raises(RuntimeError, match=message):
        _publish(
            namespace,
            chain_results=_refuse_to_write,
            write_training_summary=_refuse_to_write,
            save_run_bundle=_refuse_to_write,
        )
    assert _files(tmp_path) == before and namespace["NODE_RESULTS"] == {"stance": {"left": "by the session"}}


def test_a_reused_ancestor_is_printed_as_published_by_its_own_run(tmp_path, capsys):
    run_dir = _run_dir(tmp_path, VELOCIRAPTOR_MONGOLIENSIS)
    namespace = _namespace(run_dir, VELOCIRAPTOR_MONGOLIENSIS, "walk", _trunked_run(run_dir, VELOCIRAPTOR_MONGOLIENSIS))
    report = _publish(namespace)
    assert report is not None and set(report["deliverables"]) == {"2"}
    assert set(namespace["NODE_RESULTS"]) == {"locomotion"}
    out = capsys.readouterr().out
    assert out.rstrip().endswith("  stance: reused from another run (ancestors/stance/), published by that run")


# ---------------------------------------------------------------------------------------------- the module
def test_the_module_imports_without_stable_baselines3_torch_or_colab():
    """Publishing trains, judges and loads nothing: the module imports without SB3, torch or Colab."""
    blocked = ("stable_baselines3", "torch", "google", "google.colab", "IPython")
    code = (
        "import sys\n"
        + "".join(f"sys.modules[{name!r}] = None\n" for name in blocked)
        + "import environments.shared.notebook_publish as module\n"
        + "assert callable(module.publish_run)\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True, cwd=Path(__file__).resolve().parents[3])
