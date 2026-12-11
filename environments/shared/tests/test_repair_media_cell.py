"""The SB3 notebook's media repair cell (``REPAIR_MEDIA``) and its setup cell's renderer choice and check.

Between 2026-12-05 and 2026-12-10 every SB3 notebook run on a Colab runtime without a GPU stopped right after its
gate: ``gate_verdict.json`` and ``stage_summary.txt`` were written and no figure, replay or bundle followed (eight
runs on four commits). The setup cell set ``MUJOCO_GL=egl`` and wrote NVIDIA's EGL vendor file on every runtime and
said "EGL rendering enabled" without rendering anything. Now it picks EGL on a GPU and OSMesa otherwise, warns on a
runtime without a GPU, and renders one frame in a child process before anything trains.

The opt-in repair cell, before the publish cell, draws the figures and records the replays a judged node of the
run lacks (``reporting.regenerate_stage_media``) and says to publish the run next, since the new files are not in
its bundle. It runs here as the publish cell's tests run theirs (``test_publish_cell.py``): its source, in a
namespace of what the cells above section 5 leave, over runs the result-bundle helpers build. The library call it
makes is stubbed (``test_replay_isolation.py`` runs the real one); the publish cell that follows is the real one.
"""

from __future__ import annotations

import ast
import os
import subprocess
import sys
import types
from pathlib import Path
from typing import Any

import pytest

from environments.shared.model_id import ModelId
from environments.shared.reporting import media_runtime, stage_layout
from environments.shared.result_bundle import read_bundle_status, validate_result_bundle
from environments.shared.stage_manifest import stage_dirname

from .notebook_cells import code_cell
from .test_publish_cell import _files, _judged_run, _namespace, _publish, _run_dir, _trunked_run
from .test_sb3_notebook_pins import (
    CHAIN_CELL_MARKER,
    MANUAL_CELL_MARKER,
    NOTEBOOK_PATH,
    _all_cell_sources,
    _calls,
    _cell,
)

#: The bundle helpers' provenance is the stable one (conftest.stable_provenance), as in the publish cell's tests.
pytestmark = pytest.mark.usefixtures("stable_provenance")

REPAIR_CELL_MARKER = "# ===== REGENERATE MISSING MEDIA"
PUBLISH_CELL_MARKER = "# ===== PUBLISH THIS RUN"
VELOCIRAPTOR_MONGOLIENSIS = ModelId("velociraptor_mongoliensis", "anatomical")
#: What the repair cell must never call: it trains, judges, evaluates, probes, publishes and releases nothing.
NEVER_CALLED = (
    "train_stage",
    "evaluate_stage_checkpoints",
    "generate_stage_artifacts",
    "write_gate_verdict",
    "save_run_bundle",
    "write_training_summary",
    "halt",
    "disconnect_runtime",
)


def _repair_cell(*, repair: bool = True) -> str:
    src = _cell(REPAIR_CELL_MARKER)
    return src.replace("REPAIR_MEDIA = False", "REPAIR_MEDIA = True", 1) if repair else src


def _stub_regenerate(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    """Stand in for ``regenerate_stage_media``: draw one figure and one replay as asked, and record each step."""
    from environments.shared import reporting

    calls: list[dict[str, Any]] = []

    def regenerate(species_cfg, stage_config, stage, algorithm, stage_dir, seed, **kwargs):
        calls.append({"stage": stage, "stage_dir": Path(stage_dir), "algorithm": algorithm, "seed": seed, **kwargs})
        status = media_runtime.MediaStatus(stage_dir)
        if kwargs["figures"]:
            figures = stage_layout.figures_dir(Path(stage_dir), create=True)
            (figures / "training_curves.png").write_bytes(b"png")
            status.finish("figures", status.start("figures"), "done")
        if kwargs["replays"]:
            replays = stage_layout.replays_dir(Path(stage_dir), create=True)
            (replays / "velociraptor_mongoliensis_anatomical_ppo_hold_selected.mp4").write_bytes(b"mp4")
            status.finish("replays", status.start("replays", mode="process"), "done")
        return media_runtime.read_media_status(stage_dir)

    monkeypatch.setattr(reporting, "regenerate_stage_media", regenerate)
    return calls


def _repair_namespace(run_dir: Path, behavior: str, configs: dict) -> dict[str, Any]:
    namespace = _namespace(run_dir, VELOCIRAPTOR_MONGOLIENSIS, behavior, configs)
    shown: list[Path] = []
    namespace["display_stage_videos"] = lambda stage_dir: shown.append(Path(stage_dir))
    namespace["shown"] = shown
    return namespace


def _with_media(stage_dir: Path) -> None:
    (stage_layout.figures_dir(stage_dir, create=True) / "training_curves.png").write_bytes(b"png")
    (stage_layout.replays_dir(stage_dir, create=True) / "x_selected.mp4").write_bytes(b"mp4")


class TestShape:
    def test_it_sits_after_the_chain_loop_and_before_the_publish_heading(self):
        sources = _all_cell_sources()
        chain = next(i for i, src in enumerate(sources) if src.startswith(CHAIN_CELL_MARKER))
        repair = next(i for i, src in enumerate(sources) if src.startswith(REPAIR_CELL_MARKER))
        publish = next(i for i, src in enumerate(sources) if src.startswith(PUBLISH_CELL_MARKER))
        manual = next(i for i, src in enumerate(sources) if src.startswith(MANUAL_CELL_MARKER))
        assert chain < repair - 1 < repair < publish - 1 < publish < manual
        heading = sources[repair - 1]
        assert heading.startswith("### Regenerate missing figures and replays (opt-in)")
        for phrase in (
            "REPAIR_MEDIA = True",
            "PUBLISH_RUN = True",
            "media_status.json",
            "`complete`",
            "GPU runtime",
            "section 9's cell",
            "leave `REPAIR_MEDIA = False` in a session that trains",
        ):
            assert phrase in heading, phrase
        assert sources[publish - 1].startswith("### Publish this run")

    def test_it_is_off_by_default_and_runs_nothing_outside_its_guard(self):
        tree = ast.parse(_cell(REPAIR_CELL_MARKER))
        assert all(isinstance(node, (ast.Assign, ast.If)) for node in tree.body)
        (knob,) = [node for node in tree.body if isinstance(node, ast.Assign)]
        assert ast.unparse(knob) == "REPAIR_MEDIA = False"
        (guard,) = [node for node in tree.body if isinstance(node, ast.If)]
        assert ast.unparse(guard.test) == "REPAIR_MEDIA"

    def test_it_walks_the_chain_and_reads_the_bundle_status_before_it_regenerates_and_calls_nothing_else(self):
        tree = ast.parse(_cell(REPAIR_CELL_MARKER))
        (missing,) = _calls(tree, "missing_stage_media")
        (status,) = _calls(tree, "read_bundle_status")
        (regenerate,) = _calls(tree, "regenerate_stage_media")
        assert missing.lineno < status.lineno < regenerate.lineno
        # No raise on a complete run: a Run all that left REPAIR_MEDIA = True still reaches section 9's flush.
        assert not _calls(tree, "refuse_write_into_complete_run")
        for name in NEVER_CALLED:
            assert not _calls(tree, name), name
        assert "generate_stage_artifacts(" not in _cell(REPAIR_CELL_MARKER)


class TestRepair:
    def test_the_committed_cell_writes_nothing(self, tmp_path, monkeypatch, capsys):
        calls = _stub_regenerate(monkeypatch)
        run_dir = _run_dir(tmp_path, VELOCIRAPTOR_MONGOLIENSIS)
        configs = _judged_run(run_dir, VELOCIRAPTOR_MONGOLIENSIS, (1,))
        before = _files(run_dir)
        exec(compile(_repair_cell(repair=False), "sb3_repair", "exec"), {})
        assert _files(run_dir) == before and calls == [] and capsys.readouterr().out == ""
        del configs

    def test_a_judged_node_without_media_gets_them_and_the_run_then_publishes_complete(
        self, tmp_path, monkeypatch, capsys
    ):
        calls = _stub_regenerate(monkeypatch)
        run_dir = _run_dir(tmp_path, VELOCIRAPTOR_MONGOLIENSIS)
        configs = _judged_run(run_dir, VELOCIRAPTOR_MONGOLIENSIS, (1, 2))
        hold, locomote = (run_dir / stage_dirname(VELOCIRAPTOR_MONGOLIENSIS, ref) for ref in (1, 2))
        _with_media(hold)
        # The locomote node kept its figures (published first) and lost its replays, as a crash during them leaves.
        (stage_layout.figures_dir(locomote, create=True) / "training_curves.png").write_bytes(b"png")
        status = media_runtime.MediaStatus(locomote)
        status.finish("figures", status.start("figures"), "done")
        status.finish("replays", status.start("replays"), "crashed", detail="the worker died of SIGKILL")
        before = _files(hold)
        namespace = _repair_namespace(run_dir, "locomote", configs)
        exec(compile(_repair_cell(), "sb3_repair", "exec"), namespace)
        printed = capsys.readouterr().out
        assert [(call["stage_dir"], call["figures"], call["replays"]) for call in calls] == [(locomote, False, True)]
        assert (calls[0]["algorithm"], calls[0]["seed"]) == ("ppo", 42)
        assert namespace["shown"] == [locomote]
        assert _files(hold) == before, "a node with its media is left alone"
        assert "hold: has its figures and replays; nothing to regenerate" in printed
        assert "locomote: the last attempt: the replays step ended crashed: the worker died of SIGKILL" in printed
        assert "locomote: regenerating its replays in" in printed
        assert "Publish the run now: set PUBLISH_RUN = True" in printed
        assert read_bundle_status(run_dir) is None, "the cell writes no bundle"

        _publish(namespace)
        assert read_bundle_status(run_dir) == "complete"
        validate_result_bundle(run_dir, require_complete=True)
        manifest = (run_dir / "artifact_manifest.json").read_text(encoding="utf-8")
        locomote_dir = stage_dirname(VELOCIRAPTOR_MONGOLIENSIS, 2)
        assert f"{locomote_dir}/replays/velociraptor_mongoliensis_anatomical_ppo_hold_selected.mp4" in manifest
        assert f"{locomote_dir}/{media_runtime.MEDIA_STATUS_FILENAME}" in manifest

    def test_a_node_without_a_verdict_is_skipped(self, tmp_path, monkeypatch, capsys):
        calls = _stub_regenerate(monkeypatch)
        run_dir = _run_dir(tmp_path, VELOCIRAPTOR_MONGOLIENSIS)
        configs = _judged_run(run_dir, VELOCIRAPTOR_MONGOLIENSIS, (1,))
        hold = run_dir / stage_dirname(VELOCIRAPTOR_MONGOLIENSIS, 1)
        exec(compile(_repair_cell(), "sb3_repair", "exec"), _repair_namespace(run_dir, "locomote", configs))
        printed = capsys.readouterr().out
        assert [(call["stage_dir"], call["figures"], call["replays"]) for call in calls] == [(hold, True, True)]
        assert "locomote: no gate verdict in this run; skipped" in printed
        # The publish cell refuses a run with a chain node it cannot judge: the cell names the chain loop instead.
        assert "locomote is not judged in this run, and the publish cell refuses the run until it is" in printed
        assert "run the chain loop (section 6" in printed and "PUBLISH_RUN = True" not in printed
        with pytest.raises(RuntimeError, match="'locomote' is not judged in run"):
            _publish(_namespace(run_dir, VELOCIRAPTOR_MONGOLIENSIS, "locomote", configs))

    def test_nothing_missing_writes_nothing(self, tmp_path, monkeypatch, capsys):
        calls = _stub_regenerate(monkeypatch)
        run_dir = _run_dir(tmp_path, VELOCIRAPTOR_MONGOLIENSIS)
        configs = _judged_run(run_dir, VELOCIRAPTOR_MONGOLIENSIS, (1,))
        _with_media(run_dir / stage_dirname(VELOCIRAPTOR_MONGOLIENSIS, 1))
        before = _files(run_dir)
        exec(compile(_repair_cell(), "sb3_repair", "exec"), _repair_namespace(run_dir, "hold", configs))
        assert calls == [] and _files(run_dir) == before
        assert "Nothing regenerated" in capsys.readouterr().out

    def test_a_complete_run_is_said_to_be_immutable_and_nothing_is_written(self, tmp_path, monkeypatch, capsys):
        calls = _stub_regenerate(monkeypatch)
        run_dir = _run_dir(tmp_path, VELOCIRAPTOR_MONGOLIENSIS)
        configs = _judged_run(run_dir, VELOCIRAPTOR_MONGOLIENSIS, (1,))
        _publish(_namespace(run_dir, VELOCIRAPTOR_MONGOLIENSIS, "hold", configs))
        assert read_bundle_status(run_dir) == "complete"
        before = _files(run_dir)
        exec(compile(_repair_cell(), "sb3_repair", "exec"), _repair_namespace(run_dir, "hold", configs))
        printed = capsys.readouterr().out
        assert calls == [] and _files(run_dir) == before
        assert "WARNING: nothing regenerated" in printed and "complete bundle is immutable" in printed
        assert "the media of hold cannot be added" in printed

    def test_a_complete_run_with_nothing_missing_says_nothing_about_its_bundle(self, tmp_path, monkeypatch, capsys):
        calls = _stub_regenerate(monkeypatch)
        run_dir = _run_dir(tmp_path, VELOCIRAPTOR_MONGOLIENSIS)
        configs = _judged_run(run_dir, VELOCIRAPTOR_MONGOLIENSIS, (1,))
        _with_media(run_dir / stage_dirname(VELOCIRAPTOR_MONGOLIENSIS, 1))
        _publish(_namespace(run_dir, VELOCIRAPTOR_MONGOLIENSIS, "hold", configs))
        exec(compile(_repair_cell(), "sb3_repair", "exec"), _repair_namespace(run_dir, "hold", configs))
        printed = capsys.readouterr().out
        assert calls == [] and "WARNING" not in printed and "Nothing regenerated" in printed

    def test_media_that_finished_beside_a_crash_are_regenerated(self, tmp_path, monkeypatch, capsys):
        calls = _stub_regenerate(monkeypatch)
        run_dir = _run_dir(tmp_path, VELOCIRAPTOR_MONGOLIENSIS)
        configs = _judged_run(run_dir, VELOCIRAPTOR_MONGOLIENSIS, (1,))
        hold = run_dir / stage_dirname(VELOCIRAPTOR_MONGOLIENSIS, 1)
        # The selected replay finished and was kept; the worker then died during the final one.
        _with_media(hold)
        status = media_runtime.MediaStatus(hold)
        status.finish("figures", status.start("figures"), "done")
        status.finish(
            "replays", status.start("replays"), "timeout", detail="no frame rendered and no file written for 600 s"
        )
        exec(compile(_repair_cell(), "sb3_repair", "exec"), _repair_namespace(run_dir, "hold", configs))
        assert [(call["stage_dir"], call["figures"], call["replays"]) for call in calls] == [(hold, False, True)]
        assert "hold: the last attempt: the replays step ended timeout" in capsys.readouterr().out

    def test_an_ancestor_reused_from_another_run_is_skipped(self, tmp_path, monkeypatch, capsys):
        calls = _stub_regenerate(monkeypatch)
        run_dir = _run_dir(tmp_path, VELOCIRAPTOR_MONGOLIENSIS)
        configs = _trunked_run(run_dir, VELOCIRAPTOR_MONGOLIENSIS)
        locomote = run_dir / stage_dirname(VELOCIRAPTOR_MONGOLIENSIS, 2)
        exec(compile(_repair_cell(), "sb3_repair", "exec"), _repair_namespace(run_dir, "locomote", configs))
        printed = capsys.readouterr().out
        assert [call["stage_dir"] for call in calls] == [locomote]
        assert "hold: reused from another run; skipped" in printed

    def test_the_walk_stops_after_the_first_failed_verdict(self, tmp_path, monkeypatch, capsys):
        # The chain loop halted after hold's FAILED verdict, so locomote was never trained: the publish cell's walk.
        calls = _stub_regenerate(monkeypatch)
        run_dir = _run_dir(tmp_path, VELOCIRAPTOR_MONGOLIENSIS)
        configs = _judged_run(run_dir, VELOCIRAPTOR_MONGOLIENSIS, (1,), failed=(1,))
        hold = run_dir / stage_dirname(VELOCIRAPTOR_MONGOLIENSIS, 1)
        namespace = _repair_namespace(run_dir, "locomote", configs)
        exec(compile(_repair_cell(), "sb3_repair", "exec"), namespace)
        printed = capsys.readouterr().out
        assert [call["stage_dir"] for call in calls] == [hold], "the publish cell publishes nothing below a failure"
        assert "locomote" not in printed and "Publish the run now: set PUBLISH_RUN = True" in printed
        _publish(namespace)
        assert read_bundle_status(run_dir) == "failed"

    def test_a_verdict_the_publish_cell_would_leave_out_is_said_and_nothing_is_written(
        self, tmp_path, monkeypatch, capsys
    ):
        # A locomote verdict below hold's FAILED one (the manual cell writes such a verdict): the publish cell
        # refuses the run, so the repair cell writes no media it could not declare.
        calls = _stub_regenerate(monkeypatch)
        run_dir = _run_dir(tmp_path, VELOCIRAPTOR_MONGOLIENSIS)
        configs = _judged_run(run_dir, VELOCIRAPTOR_MONGOLIENSIS, (1, 2), failed=(1,))
        before = _files(run_dir)
        namespace = _repair_namespace(run_dir, "locomote", configs)
        exec(compile(_repair_cell(), "sb3_repair", "exec"), namespace)
        printed = capsys.readouterr().out
        assert calls == [] and _files(run_dir) == before
        assert "WARNING: nothing regenerated: 'locomote' is judged in run" in printed
        assert "it lies below 'hold', whose verdict FAILED" in printed and "would refuse to publish the run" in printed
        assert "Regenerated" not in printed
        with pytest.raises(RuntimeError, match="the bundle would leave it out"):
            _publish(namespace)

    def test_replays_refused_for_another_plant_keep_the_figures_drawn_and_say_to_publish(
        self, tmp_path, monkeypatch, capsys
    ):
        from environments.shared import reporting
        from environments.shared.plant_contract import PlantCompatibilityError

        calls = _stub_regenerate(monkeypatch)
        stub = reporting.regenerate_stage_media
        run_dir = _run_dir(tmp_path, VELOCIRAPTOR_MONGOLIENSIS)
        configs = _judged_run(run_dir, VELOCIRAPTOR_MONGOLIENSIS, (1,))
        hold = run_dir / stage_dirname(VELOCIRAPTOR_MONGOLIENSIS, 1)

        def regenerate(species_cfg, stage_config, stage, algorithm, stage_dir, seed, **kwargs):
            # The figures step runs first and publishes; the replay step then refuses the checkpoint's plant.
            stub(species_cfg, stage_config, stage, algorithm, stage_dir, seed, **{**kwargs, "replays": False})
            raise PlantCompatibilityError("the checkpoint was created for another plant of the model")

        monkeypatch.setattr(reporting, "regenerate_stage_media", regenerate)
        exec(compile(_repair_cell(), "sb3_repair", "exec"), _repair_namespace(run_dir, "hold", configs))
        printed = capsys.readouterr().out
        assert [(call["stage_dir"], call["figures"]) for call in calls] == [(hold, True)]
        assert "WARNING: hold: replays refused: the checkpoint was created for another plant" in printed
        assert "not regenerated" not in printed
        assert "Regenerated the media of hold. Publish the run now: set PUBLISH_RUN = True" in printed

    @pytest.mark.parametrize("outcome", ["crashed", "timeout"])
    def test_media_that_did_not_finish_again_are_not_sent_to_the_publish_cell(
        self, tmp_path, monkeypatch, capsys, outcome
    ):
        """Publishing a run whose target passed seals it complete: never advised while its replays are missing."""
        from environments.shared import reporting

        calls: list[dict[str, Any]] = []

        def regenerate(species_cfg, stage_config, stage, algorithm, stage_dir, seed, **kwargs):
            calls.append(kwargs)
            status = media_runtime.MediaStatus(stage_dir)
            status.finish("replays", status.start("replays", mode="process"), outcome, detail="the renderer died")
            return media_runtime.read_media_status(stage_dir)

        monkeypatch.setattr(reporting, "regenerate_stage_media", regenerate)
        run_dir = _run_dir(tmp_path, VELOCIRAPTOR_MONGOLIENSIS)
        configs = _judged_run(run_dir, VELOCIRAPTOR_MONGOLIENSIS, (1,))
        hold = run_dir / stage_dirname(VELOCIRAPTOR_MONGOLIENSIS, 1)
        (stage_layout.figures_dir(hold, create=True) / "training_curves.png").write_bytes(b"png")
        exec(compile(_repair_cell(), "sb3_repair", "exec"), _repair_namespace(run_dir, "hold", configs))
        printed = capsys.readouterr().out
        assert [(call["figures"], call["replays"]) for call in calls] == [(False, True)]
        assert f"WARNING: hold: the replays step ended {outcome}: the renderer died" in printed
        assert (
            "WARNING: the replays of hold did not finish again (above). When the renderer stalled, crashed or raised, "
            "run this cell again on a runtime whose setup render check passes"
        ) in printed
        assert "Publish the run only once the media above are drawn, or to give them up for good" in printed
        assert "Publish the run now" not in printed and "Regenerated" not in printed
        assert "matplotlib" not in printed

    def test_figures_that_fail_again_are_not_sent_to_another_runtime(self, tmp_path, monkeypatch, capsys):
        """The figures are drawn with matplotlib: a figure group that raises raises on any runtime, so the cell names
        no runtime switch for it, and leaves publishing (which gives the figures up) to the user."""
        from environments.shared import reporting

        def regenerate(species_cfg, stage_config, stage, algorithm, stage_dir, seed, **kwargs):
            status = media_runtime.MediaStatus(stage_dir)
            status.finish("figures", status.start("figures"), "failed", failed=["gate_progress"])
            return media_runtime.read_media_status(stage_dir)

        monkeypatch.setattr(reporting, "regenerate_stage_media", regenerate)
        run_dir = _run_dir(tmp_path, VELOCIRAPTOR_MONGOLIENSIS)
        configs = _judged_run(run_dir, VELOCIRAPTOR_MONGOLIENSIS, (1,))
        hold = run_dir / stage_dirname(VELOCIRAPTOR_MONGOLIENSIS, 1)
        (stage_layout.replays_dir(hold, create=True) / "x_selected.mp4").write_bytes(b"mp4")
        exec(compile(_repair_cell(), "sb3_repair", "exec"), _repair_namespace(run_dir, "hold", configs))
        printed = capsys.readouterr().out
        assert "WARNING: hold: the figures step ended failed: gate_progress" in printed
        assert (
            "WARNING: figures of hold failed again (the traceback is above). Figures are drawn with matplotlib, not "
            "the renderer, so this cell fails the same way on any runtime until that cause is fixed."
        ) in printed
        assert "Publish the run only once the media above are drawn, or to give them up for good" in printed
        assert "render check" not in printed and "GPU" not in printed
        assert "Publish the run now" not in printed and "Regenerated" not in printed

    def test_replays_and_figures_that_both_fail_again_each_get_their_remedy(self, tmp_path, monkeypatch, capsys):
        from environments.shared import reporting

        def regenerate(species_cfg, stage_config, stage, algorithm, stage_dir, seed, **kwargs):
            status = media_runtime.MediaStatus(stage_dir)
            status.finish("figures", status.start("figures"), "failed", failed=["gate_progress"])
            status.finish("replays", status.start("replays", mode="process"), "timeout", detail="no frame rendered")
            return media_runtime.read_media_status(stage_dir)

        monkeypatch.setattr(reporting, "regenerate_stage_media", regenerate)
        run_dir = _run_dir(tmp_path, VELOCIRAPTOR_MONGOLIENSIS)
        configs = _judged_run(run_dir, VELOCIRAPTOR_MONGOLIENSIS, (1,))
        exec(compile(_repair_cell(), "sb3_repair", "exec"), _repair_namespace(run_dir, "hold", configs))
        printed = capsys.readouterr().out
        assert "WARNING: the replays of hold did not finish again (above)." in printed
        assert "WARNING: figures of hold failed again (the traceback is above)." in printed
        assert printed.count("Publish the run only once the media above are drawn") == 1
        assert "Publish the run now" not in printed

    def test_a_node_judged_on_another_task_is_said_and_the_rest_go_on(self, tmp_path, monkeypatch, capsys):
        from environments.shared import reporting
        from environments.shared.reporting import StageConfigMismatchError

        calls = _stub_regenerate(monkeypatch)
        stub = reporting.regenerate_stage_media
        run_dir = _run_dir(tmp_path, VELOCIRAPTOR_MONGOLIENSIS)
        configs = _judged_run(run_dir, VELOCIRAPTOR_MONGOLIENSIS, (1, 2))

        def regenerate(species_cfg, stage_config, stage, *args, **kwargs):
            if stage == 1:
                raise StageConfigMismatchError("its verdict was judged on another stage than this checkout configures")
            return stub(species_cfg, stage_config, stage, *args, **kwargs)

        monkeypatch.setattr(reporting, "regenerate_stage_media", regenerate)
        exec(compile(_repair_cell(), "sb3_repair", "exec"), _repair_namespace(run_dir, "locomote", configs))
        printed = capsys.readouterr().out
        assert [call["stage"] for call in calls] == [2]
        assert "WARNING: hold: not regenerated: its verdict was judged on another stage" in printed
        # Hold's media can still be drawn at its training commit: publishing now would give them up, so it is not
        # advised.
        assert (
            "WARNING: hold was not regenerated (above): draw its media first at the commit its stage was trained at."
        ) in printed
        assert (
            "Regenerated the media of locomote. Publish the run only once the media above are drawn, or to give them "
            "up for good"
        ) in printed
        assert "Publish the run now" not in printed and "render check" not in printed

    def test_a_refusal_for_another_cause_is_fixed_here_not_at_the_training_commit(self, tmp_path, monkeypatch, capsys):
        """Only a verdict judged on another task or gate is drawn at the stage's training commit; any other refusal (a
        mistyped replay variable, here) names a cause this session fixes."""
        from environments.shared import reporting

        def regenerate(*args, **kwargs):
            # regenerate_stage_media reads the replay settings before it writes anything, as here.
            media_runtime.resolve_replay_settings(None, None)
            raise AssertionError("a mistyped MESOZOIC_REPLAY_TIMEOUT_S is refused")

        monkeypatch.setattr(reporting, "regenerate_stage_media", regenerate)
        monkeypatch.setenv("MESOZOIC_REPLAY_ISOLATION", "process")
        monkeypatch.setenv("MESOZOIC_REPLAY_TIMEOUT_S", "10m")
        run_dir = _run_dir(tmp_path, VELOCIRAPTOR_MONGOLIENSIS)
        configs = _judged_run(run_dir, VELOCIRAPTOR_MONGOLIENSIS, (1,))
        exec(compile(_repair_cell(), "sb3_repair", "exec"), _repair_namespace(run_dir, "hold", configs))
        printed = capsys.readouterr().out
        assert "WARNING: hold: not regenerated: MESOZOIC_REPLAY_TIMEOUT_S" in printed
        assert (
            "WARNING: hold was not regenerated (above): fix the cause its warning names, then run this cell again."
        ) in printed
        assert "Publish the run only once the media above are drawn" in printed
        assert "trained at" not in printed and "Publish the run now" not in printed

    def test_the_cell_runs_on_the_library_of_2026_12_10_which_had_no_mismatch_error(
        self, tmp_path, monkeypatch, capsys
    ):
        """The cell's advice can name a stage's training commit as REPO_REF; the first library with this cell raised
        every refusal as a plain ValueError, which the cell then says as one to fix here."""
        from environments.shared import reporting

        monkeypatch.delattr(reporting, "StageConfigMismatchError")

        def regenerate(*args, **kwargs):
            raise ValueError("its verdict was judged on another stage than this checkout configures")

        monkeypatch.setattr(reporting, "regenerate_stage_media", regenerate)
        run_dir = _run_dir(tmp_path, VELOCIRAPTOR_MONGOLIENSIS)
        configs = _judged_run(run_dir, VELOCIRAPTOR_MONGOLIENSIS, (1,))
        exec(compile(_repair_cell(), "sb3_repair", "exec"), _repair_namespace(run_dir, "hold", configs))
        printed = capsys.readouterr().out
        assert "WARNING: hold: not regenerated: its verdict was judged on another stage" in printed
        assert "fix the cause its warning names, then run this cell again" in printed
        assert "Publish the run now" not in printed

    def test_figures_that_fail_before_the_replays_are_refused_for_another_plant_are_not_published_as_drawn(
        self, tmp_path, monkeypatch, capsys
    ):
        """A plant refusal leaves the replays to no one, but figures that failed are still the figures' to fix."""
        from environments.shared import reporting
        from environments.shared.plant_contract import PlantCompatibilityError

        def regenerate(species_cfg, stage_config, stage, algorithm, stage_dir, seed, **kwargs):
            status = media_runtime.MediaStatus(stage_dir)
            status.finish("figures", status.start("figures"), "failed", failed=["graphs"])
            status.finish("replays", status.start("replays"), "failed", detail="plant incompatible: another plant")
            raise PlantCompatibilityError("the checkpoint was created for another plant of the model")

        monkeypatch.setattr(reporting, "regenerate_stage_media", regenerate)
        run_dir = _run_dir(tmp_path, VELOCIRAPTOR_MONGOLIENSIS)
        configs = _judged_run(run_dir, VELOCIRAPTOR_MONGOLIENSIS, (1,))
        namespace = _repair_namespace(run_dir, "hold", configs)
        exec(compile(_repair_cell(), "sb3_repair", "exec"), namespace)
        printed = capsys.readouterr().out
        assert "WARNING: hold: replays refused: the checkpoint was created for another plant" in printed
        assert "WARNING: hold: the figures step ended failed: graphs" in printed
        assert "WARNING: figures of hold failed again (the traceback is above)." in printed
        # The replays' own record line is not repeated beside the refusal, and no runtime is advised for them.
        assert "the replays step ended failed" not in printed and "render check" not in printed
        assert "Publish the run only once the media above are drawn" in printed
        assert "Publish the run now" not in printed and "Regenerated" not in printed
        assert namespace["shown"] == []

    def test_a_run_published_under_another_target_is_refused_before_anything_is_written(self, tmp_path, monkeypatch):
        calls = _stub_regenerate(monkeypatch)
        run_dir = _run_dir(tmp_path, VELOCIRAPTOR_MONGOLIENSIS)
        configs = _judged_run(run_dir, VELOCIRAPTOR_MONGOLIENSIS, (1,), failed=(1,))
        _publish(_namespace(run_dir, VELOCIRAPTOR_MONGOLIENSIS, "hold", configs))
        assert read_bundle_status(run_dir) == "failed", "published, and not complete: the repair may write into it"
        before = _files(run_dir)
        with pytest.raises(RuntimeError, match="records the target deliverable"):
            exec(compile(_repair_cell(), "sb3_repair", "exec"), _repair_namespace(run_dir, "locomote", configs))
        assert calls == [] and _files(run_dir) == before


# ------------------------------------------------------------------------------------------------- the setup cell


def _setup_tree() -> ast.Module:
    return ast.parse(code_cell(NOTEBOOK_PATH, "REPO_REF ="))


def _renderer_choice() -> ast.Module:
    """The statements of the setup cell's ``if IN_COLAB:`` block before its Git block (``import pathlib``)."""
    (colab,) = [
        node for node in _setup_tree().body if isinstance(node, ast.If) and ast.unparse(node.test) == "IN_COLAB"
    ]
    start = next(
        i for i, node in enumerate(colab.body) if isinstance(node, ast.Import) and node.names[0].name == "pathlib"
    )
    return ast.fix_missing_locations(ast.Module(body=colab.body[:start], type_ignores=[]))


def _render_check() -> ast.Module:
    """The setup cell's top-level render check, after its install."""
    (check,) = [
        node
        for node in _setup_tree().body
        if isinstance(node, ast.If) and ast.unparse(node.test) == "IN_COLAB and 'MUJOCO_GL' in os.environ"
    ]
    return ast.fix_missing_locations(ast.Module(body=[check], type_ignores=[]))


def _choice_namespace(*, imported: tuple[str, ...] = ()) -> dict[str, Any]:
    """The renderer choice's globals: a ``sys`` whose modules are *imported* only (this test process imports MuJoCo)."""
    return {"os": os, "sys": types.SimpleNamespace(executable=sys.executable, modules=dict.fromkeys(imported))}


def _check_namespace(*, has_gpu: bool = False, imported: tuple[str, ...] = ()) -> dict[str, Any]:
    """The render check's globals: the setup cell's ``HAS_GPU``, and a ``sys`` whose modules are *imported* only."""
    fake_sys = types.SimpleNamespace(executable=sys.executable, modules=dict.fromkeys(imported))
    return {"os": os, "sys": fake_sys, "IN_COLAB": True, "HAS_GPU": has_gpu}


class TestSetupRenderer:
    @pytest.fixture
    def render_runtime(self, monkeypatch):
        """The render check's view of a Colab runtime: its child probe (by ``MUJOCO_GL``), ``apt-get`` and OSMesa."""
        import ctypes.util

        monkeypatch.setenv("MUJOCO_GL", "egl")
        monkeypatch.setenv("PYOPENGL_PLATFORM", "")
        monkeypatch.delenv("PYOPENGL_PLATFORM")
        state: dict[str, Any] = {
            "probe": {},
            "stderr": "",
            "imports": True,
            "osmesa": None,
            "apt_installs": True,
            "commands": [],
            "probes": [],
            "probed_with": [],
        }

        def fake_run(command, **kwargs):
            state["commands"].append(list(command))
            assert kwargs.get("check") is False
            if command[0] == "apt-get":
                if "install" in command and state["apt_installs"]:
                    state["osmesa"] = "libOSMesa.so.8"
                return subprocess.CompletedProcess(command, 0 if state["apt_installs"] else 100, stdout="", stderr="")
            assert command[:2] == [sys.executable, "-c"] and kwargs["timeout"] == 300
            state["probes"].append(list(command))
            backend = os.environ["MUJOCO_GL"]
            state["probed_with"].append(backend)
            if backend == "osmesa":
                assert os.environ.get("PYOPENGL_PLATFORM") == "osmesa"
            returncode = state["probe"][backend]
            if returncode is None:
                raise subprocess.TimeoutExpired(command, kwargs["timeout"])
            stdout = "mujoco imported\n" + ("255\n" if returncode == 0 else "") if state["imports"] else ""
            return subprocess.CompletedProcess(command, returncode, stdout=stdout, stderr=state["stderr"])

        monkeypatch.setattr(subprocess, "run", fake_run)
        monkeypatch.setattr(ctypes.util, "find_library", lambda name: state["osmesa"] if name == "OSMesa" else None)
        return state

    @pytest.fixture
    def runtime(self, monkeypatch):
        """The setup cell's view of a Colab runtime: ``nvidia-smi``, ``apt-get`` and the OSMesa library, faked."""
        import ctypes.util

        for name in ("MUJOCO_GL", "PYOPENGL_PLATFORM"):
            # Set, then deleted, so monkeypatch restores the variable (or its absence) after the cell has set it.
            monkeypatch.setenv(name, "")
            monkeypatch.delenv(name)
        state: dict[str, Any] = {"gpu": None, "gpu_rc": 0, "osmesa": None, "apt_installs": True, "commands": []}

        def fake_run(command, **kwargs):
            state["commands"].append(list(command))
            if command[0] == "nvidia-smi":
                if state["gpu"] is None:
                    raise FileNotFoundError("nvidia-smi")
                return subprocess.CompletedProcess(command, state["gpu_rc"], stdout=state["gpu"], stderr="")
            assert kwargs.get("check") is False, "an apt-get failure must not stop the setup"
            if "install" in command and state["apt_installs"]:
                state["osmesa"] = "libOSMesa.so.8"
            return subprocess.CompletedProcess(command, 0 if state["apt_installs"] else 100, stdout="", stderr="")

        monkeypatch.setattr(subprocess, "run", fake_run)
        monkeypatch.setattr(ctypes.util, "find_library", lambda name: state["osmesa"] if name == "OSMesa" else None)
        vendor = "/usr/share/glvnd/egl_vendor.d/10_nvidia.json"
        real_exists = os.path.exists
        monkeypatch.setattr(os.path, "exists", lambda path: path == vendor or real_exists(path))
        return state

    def test_a_gpu_runtime_renders_with_egl(self, runtime, capsys):
        runtime["gpu"] = "GPU 0: NVIDIA L4 (UUID: GPU-0)\n"
        namespace = _choice_namespace()
        exec(compile(_renderer_choice(), "sb3_setup", "exec"), namespace)
        assert namespace["HAS_GPU"] is True
        assert os.environ["MUJOCO_GL"] == "egl" and "PYOPENGL_PLATFORM" not in os.environ
        assert runtime["commands"] == [["nvidia-smi", "-L"]]
        assert "WARNING" not in capsys.readouterr().out

    @pytest.mark.parametrize("installed", [False, True], ids=["osmesa_missing", "osmesa_installed"])
    def test_a_runtime_without_a_gpu_renders_with_osmesa_and_says_so(self, runtime, capsys, installed):
        runtime["osmesa"] = "libOSMesa.so.8" if installed else None
        namespace = _choice_namespace()
        exec(compile(_renderer_choice(), "sb3_setup", "exec"), namespace)
        assert namespace["HAS_GPU"] is False
        assert os.environ["MUJOCO_GL"] == "osmesa" and os.environ["PYOPENGL_PLATFORM"] == "osmesa"
        apt = [command for command in runtime["commands"] if command[0] == "apt-get"]
        assert apt == (
            [] if installed else [["apt-get", "-qq", "update"], ["apt-get", "-qq", "install", "-y", "libosmesa6"]]
        )
        printed = capsys.readouterr().out
        assert "WARNING: this runtime has no GPU" in printed and "Change runtime type" in printed
        assert "software (OSMesa)" in printed

    def test_osmesa_that_cannot_be_installed_falls_back_to_egl_which_imports(self, runtime, capsys):
        # mujoco does not import with MUJOCO_GL=osmesa and no library (PyOpenGL logs the failed load and returns
        # None); EGL imports, and may render through Mesa.
        runtime["apt_installs"] = False
        namespace = _choice_namespace()
        exec(compile(_renderer_choice(), "sb3_setup", "exec"), namespace)
        assert namespace["HAS_GPU"] is False
        assert os.environ["MUJOCO_GL"] == "egl" and "PYOPENGL_PLATFORM" not in os.environ
        printed = capsys.readouterr().out
        assert "WARNING: this runtime has no GPU" in printed and "could not be installed" in printed

    def test_an_nvidia_smi_that_lists_no_gpu_is_no_gpu(self, runtime):
        runtime["gpu"] = "No devices were found\n"
        namespace = _choice_namespace()
        exec(compile(_renderer_choice(), "sb3_setup", "exec"), namespace)
        assert namespace["HAS_GPU"] is False and os.environ["MUJOCO_GL"] == "osmesa"

    def test_an_nvidia_smi_that_fails_is_no_gpu_whatever_it_prints(self, runtime):
        # A driver that cannot reach its GPU exits non-zero; its output can still name the GPU.
        runtime["gpu"], runtime["gpu_rc"] = "GPU 0: NVIDIA L4 (UUID: GPU-0)\nUnable to determine the device handle\n", 9
        namespace = _choice_namespace()
        exec(compile(_renderer_choice(), "sb3_setup", "exec"), namespace)
        assert namespace["HAS_GPU"] is False and os.environ["MUJOCO_GL"] == "osmesa"

    def test_a_gpu_runtime_drops_an_osmesa_platform_left_from_before(self, runtime, monkeypatch):
        # EGL with PYOPENGL_PLATFORM=osmesa imports MuJoCo without its Renderer.
        monkeypatch.setenv("PYOPENGL_PLATFORM", "osmesa")
        runtime["gpu"] = "GPU 0: NVIDIA L4 (UUID: GPU-0)\n"
        exec(compile(_renderer_choice(), "sb3_setup", "exec"), _choice_namespace())
        assert os.environ["MUJOCO_GL"] == "egl" and "PYOPENGL_PLATFORM" not in os.environ

    @pytest.mark.parametrize("gpu", ["GPU 0: NVIDIA L4 (UUID: GPU-0)\n", None], ids=["gpu", "no_gpu"])
    def test_a_rerun_after_mujoco_is_imported_keeps_the_renderer_the_session_chose(
        self, runtime, monkeypatch, capsys, gpu
    ):
        # The render check switched this session to OSMesa (EGL did not render) and MuJoCo was imported since: the
        # replays' children must keep rendering as this process does.
        monkeypatch.setenv("MUJOCO_GL", "osmesa")
        monkeypatch.setenv("PYOPENGL_PLATFORM", "osmesa")
        runtime["gpu"] = gpu
        namespace = _choice_namespace(imported=("mujoco",))
        exec(compile(_renderer_choice(), "sb3_setup", "exec"), namespace)
        assert namespace["HAS_GPU"] is (gpu is not None)
        assert os.environ["MUJOCO_GL"] == "osmesa" and os.environ["PYOPENGL_PLATFORM"] == "osmesa"
        assert not [command for command in runtime["commands"] if command[0] == "apt-get"]
        printed = capsys.readouterr().out
        assert "MuJoCo is already imported in this session with MUJOCO_GL=osmesa; keeping it" in printed
        assert "WARNING" not in printed

    @pytest.mark.parametrize(
        ("returncode", "stderr", "expected"),
        [
            (0, "", "Rendering checked: MuJoCo renders a frame with MUJOCO_GL=egl."),
            (-11, "", "WARNING: MuJoCo could not render a frame with MUJOCO_GL=egl (killed by signal 11: no output)."),
            (
                1,
                "Traceback\nmujoco.FatalError: gladLoadGL error\n",
                "(exit code 1: mujoco.FatalError: gladLoadGL error)",
            ),
            (None, "", "(no frame within 300 s)"),
        ],
        ids=["renders", "crashes", "fails", "hangs"],
    )
    def test_the_render_check_runs_one_frame_in_a_child(
        self, render_runtime, monkeypatch, capsys, returncode, stderr, expected
    ):
        # No OSMesa to fall back on (its install fails), so the EGL check's outcome is the cell's.
        render_runtime["osmesa"], render_runtime["apt_installs"] = None, False
        render_runtime["probe"] = {"egl": returncode}
        render_runtime["stderr"] = stderr
        exec(compile(_render_check(), "sb3_setup_check", "exec"), _check_namespace())
        assert [command[:2] for command in render_runtime["probes"]] == [[sys.executable, "-c"]]
        printed = capsys.readouterr().out
        assert expected in printed
        assert os.environ["MUJOCO_GL"] == "egl" and "PYOPENGL_PLATFORM" not in os.environ
        if returncode != 0:
            assert "Training and the gates are unaffected" in printed
            # The repair cell cannot add replays to a run sealed complete: the warning says to switch first.
            assert "sealed complete without them" in printed and "Switch to a GPU runtime before training" in printed

    def test_on_a_gpu_runtime_a_renderer_that_fails_is_not_fixed_by_switching_to_a_gpu(self, render_runtime, capsys):
        render_runtime["osmesa"], render_runtime["apt_installs"] = None, False
        render_runtime["probe"] = {"egl": -11}
        exec(compile(_render_check(), "sb3_setup_check", "exec"), _check_namespace(has_gpu=True))
        printed = capsys.readouterr().out
        assert "WARNING: MuJoCo could not render a frame with MUJOCO_GL=egl (killed by signal 11" in printed
        assert "Restart the session (Runtime > Restart session)" in printed and "Switch to a GPU" not in printed

    @pytest.mark.parametrize("has_gpu", [True, False], ids=["gpu", "no_gpu"])
    @pytest.mark.parametrize("installed", [True, False], ids=["osmesa_installed", "osmesa_missing"])
    def test_egl_that_does_not_render_falls_back_to_osmesa(self, render_runtime, capsys, has_gpu, installed):
        render_runtime["osmesa"] = "libOSMesa.so.8" if installed else None
        render_runtime["probe"] = {"egl": 1, "osmesa": 0}
        render_runtime["stderr"] = "Traceback\nmujoco.FatalError: an OpenGL platform library has not been loaded\n"
        exec(compile(_render_check(), "sb3_setup_check", "exec"), _check_namespace(has_gpu=has_gpu))
        assert os.environ["MUJOCO_GL"] == "osmesa" and os.environ["PYOPENGL_PLATFORM"] == "osmesa"
        assert render_runtime["probed_with"] == ["egl", "osmesa"]
        apt = [command for command in render_runtime["commands"] if command[0] == "apt-get"]
        assert apt == (
            [] if installed else [["apt-get", "-qq", "update"], ["apt-get", "-qq", "install", "-y", "libosmesa6"]]
        )
        printed = capsys.readouterr().out
        assert (
            "Rendering checked: EGL could not render a frame here (exit code 1: mujoco.FatalError: an OpenGL platform "
            "library has not been loaded), so MuJoCo renders with MUJOCO_GL=osmesa" in printed
        )
        assert "WARNING" not in printed

    def test_when_osmesa_does_not_render_either_egl_stays_and_both_failures_are_said(self, render_runtime, capsys):
        render_runtime["osmesa"] = "libOSMesa.so.8"
        render_runtime["probe"] = {"egl": 1, "osmesa": -6}
        render_runtime["stderr"] = "Traceback\nmujoco.FatalError: gladLoadGL error\n"
        exec(compile(_render_check(), "sb3_setup_check", "exec"), _check_namespace())
        assert os.environ["MUJOCO_GL"] == "egl" and "PYOPENGL_PLATFORM" not in os.environ
        printed = capsys.readouterr().out
        assert (
            "WARNING: MuJoCo could not render a frame with MUJOCO_GL=egl (exit code 1: mujoco.FatalError: gladLoadGL "
            "error; OSMesa, tried next, failed too: killed by signal 6: mujoco.FatalError: gladLoadGL error)" in printed
        )

    def test_no_switch_once_mujoco_is_imported_here(self, render_runtime, capsys):
        # MuJoCo reads MUJOCO_GL when it is imported, so a switch after that would not reach this process.
        render_runtime["osmesa"] = "libOSMesa.so.8"
        render_runtime["probe"] = {"egl": 1, "osmesa": 0}
        exec(compile(_render_check(), "sb3_setup_check", "exec"), _check_namespace(imported=("mujoco",)))
        assert os.environ["MUJOCO_GL"] == "egl" and render_runtime["probed_with"] == ["egl"]
        assert "WARNING: MuJoCo could not render a frame with MUJOCO_GL=egl" in capsys.readouterr().out

    def test_a_mujoco_that_does_not_import_stops_the_setup(self, render_runtime, monkeypatch, capsys):
        monkeypatch.setenv("MUJOCO_GL", "osmesa")
        monkeypatch.setenv("PYOPENGL_PLATFORM", "osmesa")
        error = "AttributeError: 'NoneType' object has no attribute 'glGetError'"
        render_runtime["probe"] = {"osmesa": 1}
        render_runtime["imports"] = False
        render_runtime["stderr"] = f"Traceback\n{error}\n"
        with pytest.raises(RuntimeError, match="MuJoCo does not import with MUJOCO_GL=osmesa") as raised:
            exec(compile(_render_check(), "sb3_setup_check", "exec"), _check_namespace())
        assert error in str(raised.value) and "cannot train" in str(raised.value)
        assert "Training and the gates are unaffected" not in capsys.readouterr().out
        assert render_runtime["probed_with"] == ["osmesa"]

    def test_the_render_check_is_skipped_locally(self, monkeypatch, capsys):
        monkeypatch.setattr(subprocess, "run", lambda *args, **kwargs: pytest.fail("ran the render check locally"))
        exec(compile(_render_check(), "sb3_setup_check", "exec"), {"os": os, "sys": sys, "IN_COLAB": False})
        assert capsys.readouterr().out == ""

    def test_the_probe_prints_a_render_error_on_one_line(self, tmp_path):
        # PyOpenGL's EGLError spans several lines; the cell reads the probe's last stderr line.
        fake = tmp_path / "fake_mujoco"
        (fake / "mujoco").mkdir(parents=True)
        (fake / "mujoco" / "__init__.py").write_text(
            "class _Model:\n"
            "    pass\n"
            "class MjModel:\n"
            "    @staticmethod\n"
            "    def from_xml_string(xml):\n"
            "        return _Model()\n"
            "def MjData(model):\n"
            "    return None\n"
            "def mj_forward(model, data):\n"
            "    pass\n"
            "class EGLError(Exception):\n"
            "    pass\n"
            "class _Context:\n"
            "    def __del__(self):\n"
            "        print('AttributeError: a destructor speaking last', file=__import__('sys').stderr)\n"
            "def Renderer(model, width, height):\n"
            "    context = _Context()\n"
            "    raise EGLError(\"EGLError(\\n\\terr = EGL_BAD_ACCESS,\\n\\tbaseOperation = 'eglMakeCurrent'\\n)\")\n",
            encoding="utf-8",
        )
        namespace: dict[str, Any] = {}
        (check,) = _render_check().body
        assert isinstance(check, ast.If)
        probe = next(node for node in check.body if isinstance(node, ast.Assign))
        exec(compile(ast.fix_missing_locations(ast.Module(body=[probe], type_ignores=[])), "probe", "exec"), namespace)
        result = subprocess.run(
            [sys.executable, "-c", namespace["_RENDER_PROBE"]],
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
            env={**os.environ, "PYTHONPATH": str(fake)},
        )
        assert result.returncode == 1 and result.stdout.strip() == "mujoco imported"
        last = result.stderr.strip().splitlines()[-1]
        assert last == "EGLError: EGLError( err = EGL_BAD_ACCESS, baseOperation = 'eglMakeCurrent' )", result.stderr

    @pytest.mark.skipif(not os.environ.get("MUJOCO_GL"), reason="renders only where a headless backend is set up")
    def test_the_render_check_renders_here(self):
        namespace: dict[str, Any] = {}
        (check,) = _render_check().body
        assert isinstance(check, ast.If)
        probe = next(node for node in check.body if isinstance(node, ast.Assign))
        exec(compile(ast.fix_missing_locations(ast.Module(body=[probe], type_ignores=[])), "probe", "exec"), namespace)
        result = subprocess.run(
            [sys.executable, "-c", namespace["_RENDER_PROBE"]], capture_output=True, text=True, timeout=300, check=False
        )
        assert result.returncode == 0, result.stderr
        imported, frame = result.stdout.strip().splitlines()
        assert imported == "mujoco imported"
        assert int(frame) > 0, "the frame shows the lit sphere"
