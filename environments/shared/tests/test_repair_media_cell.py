"""The SB3 training workflow's opt-in media repair step.

Exercise the production repair step on incomplete runs. Only regeneration is stubbed
here. The renderer tests exercise real media generation, and the publication tests
provide the shared fixtures and real publication step.
"""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Any

import pytest

from environments.shared.model_id import ModelId
from environments.shared.reporting import media_runtime, stage_layout
from environments.shared.result_bundle import initialize_result_bundle, read_bundle_status, validate_result_bundle
from environments.shared.stage_manifest import stage_dirname
from notebook_support.sb3.session import Runtime, TrainingConfig, TrainingSession

from .test_publish_cell import (
    FIXTURE_PROTOCOL,
    _chain_loop_write,
    _files,
    _initialize_run,
    _judged_run,
    _namespace,
    _plant,
    _publish,
    _run_dir,
    _trunked_run,
)
from .test_sb3_notebook_pins import (
    REPO_ROOT,
    _calls,
    _cell,
)

#: The bundle helpers' provenance is the stable one (conftest.stable_provenance), as in the publisher's tests.
pytestmark = pytest.mark.usefixtures("stable_provenance")

REPAIR_CELL_MARKER = "# ===== REGENERATE MISSING MEDIA"
VELOCIRAPTOR_MONGOLIENSIS = ModelId("velociraptor_mongoliensis", "anatomical")
#: What the repair step must never call: it trains, judges, evaluates, probes, publishes and releases nothing.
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
    return f"REPAIR_MEDIA = {repair!r}\n{_cell(REPAIR_CELL_MARKER)}"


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
    namespace["display_inline"] = True
    shown: list[Path] = []
    namespace["display_stage_videos"] = lambda stage_dir: shown.append(Path(stage_dir))
    namespace["shown"] = shown
    return namespace


def _with_media(stage_dir: Path) -> None:
    (stage_layout.figures_dir(stage_dir, create=True) / "training_curves.png").write_bytes(b"png")
    (stage_layout.replays_dir(stage_dir, create=True) / "x_selected.mp4").write_bytes(b"mp4")


class TestShape:
    def test_repair_is_opt_in_and_documented(self):
        config = TrainingConfig(species="velociraptor_mongoliensis", embodiment="anatomical")
        assert config.mode == "train"
        guide = (REPO_ROOT / "docs" / "SB3_TRAINING.md").read_text(encoding="utf-8")
        assert guide.index('MODE = "repair"') < guide.index('MODE = "publish"')
        assert "media_status.json" in guide and "completed bundle" in guide
        (guard,) = ast.parse(_cell(REPAIR_CELL_MARKER)).body
        assert isinstance(guard, ast.If) and ast.unparse(guard.test) == "REPAIR_MEDIA"

    def test_it_walks_the_chain_and_reads_the_bundle_status_before_it_regenerates_and_calls_nothing_else(self):
        tree = ast.parse(_cell(REPAIR_CELL_MARKER))
        (walk,) = _calls(tree, "walk")
        (omitted,) = _calls(tree, "omitted_verdict")
        (missing,) = _calls(tree, "missing_stage_media")
        (status,) = _calls(tree, "read_bundle_status")
        (regenerate,) = _calls(tree, "regenerate_stage_media")
        assert walk.lineno < missing.lineno < omitted.lineno < status.lineno < regenerate.lineno
        # A complete legacy bundle is skipped without writing or raising.
        assert not _calls(tree, "refuse_write_into_complete_run")
        reader = ast.parse((REPO_ROOT / "notebook_support/sb3/recorded_chain.py").read_text(encoding="utf-8"))
        for name in NEVER_CALLED:
            assert not _calls(tree, name), name
            assert not _calls(reader, name), name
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
        assert "Publish the run now. Select publish mode and keep the same RUN_ID" in printed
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
        # The publisher refuses a run with a chain node it cannot judge: the cell names the chain loop instead.
        assert "locomote is not judged in this run. Leave repair mode" in printed
        assert "set STAGE_OVERRIDE and restore TRUNK_FROM" in printed and "publish mode" not in printed
        with pytest.raises(RuntimeError, match="'locomote' is not judged in run"):
            _publish(_namespace(run_dir, VELOCIRAPTOR_MONGOLIENSIS, "locomote", configs))

    def test_a_legacy_verdict_shadowed_by_a_newer_directory_is_not_a_failed_ancestor(
        self, tmp_path, monkeypatch, capsys
    ):
        calls = _stub_regenerate(monkeypatch)
        model = VELOCIRAPTOR_MONGOLIENSIS
        run_dir = _run_dir(tmp_path, model)
        configs = _judged_run(run_dir, model, (1, 2))
        hold = run_dir / stage_dirname(model, 1)
        hold.rename(run_dir / "stage1")
        hold.mkdir()
        before = _files(run_dir)
        exec(compile(_repair_cell(), "sb3_repair", "exec"), _repair_namespace(run_dir, "locomote", configs))
        printed = capsys.readouterr().out
        assert calls == [] and _files(run_dir) == before
        assert "WARNING: nothing regenerated: 'hold' is judged in run" in printed
        assert "different directory" in printed and "whose verdict FAILED" not in printed

    def test_nothing_missing_writes_nothing(self, tmp_path, monkeypatch, capsys):
        calls = _stub_regenerate(monkeypatch)
        run_dir = _run_dir(tmp_path, VELOCIRAPTOR_MONGOLIENSIS)
        configs = _judged_run(run_dir, VELOCIRAPTOR_MONGOLIENSIS, (1,))
        _with_media(run_dir / stage_dirname(VELOCIRAPTOR_MONGOLIENSIS, 1))
        before = _files(run_dir)
        exec(compile(_repair_cell(), "sb3_repair", "exec"), _repair_namespace(run_dir, "hold", configs))
        assert calls == [] and _files(run_dir) == before
        assert "Nothing regenerated" in capsys.readouterr().out

    def test_a_complete_legacy_run_is_said_to_be_immutable_and_nothing_is_written(self, tmp_path, monkeypatch, capsys):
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

    @pytest.mark.parametrize(("target", "status"), [("hold", "complete"), ("locomote", "partial")])
    @pytest.mark.parametrize("structured", [False, True])
    @pytest.mark.parametrize("display_inline", [False, True])
    def test_repair_refreshes_reports_without_republishing(
        self, tmp_path, monkeypatch, capsys, target, status, structured, display_inline
    ):
        from environments.shared import plant_contract, result_bundle
        from environments.shared.result_bundle import provenance
        from notebook_support.sb3 import curriculum

        calls = _stub_regenerate(monkeypatch)
        model = VELOCIRAPTOR_MONGOLIENSIS
        run_dir = _run_dir(tmp_path, model)
        _initialize_run(run_dir, model, structured=structured)
        configs = _judged_run(run_dir, model, (1,))
        namespace = _namespace(run_dir, model, target, configs)
        if target == "hold":
            _publish(namespace)
        else:
            _chain_loop_write(namespace, "hold")
        assert read_bundle_status(run_dir) == status
        before = _files(run_dir)
        prefix = "publication/" if structured else ""
        assert all(
            prefix + name in before for name in ("summary.json", "collected_results.csv", "artifact_manifest.json")
        )
        capsys.readouterr()

        # Reopen in a fresh process. Match the fixture's three-episode publication protocol and plant.
        def initialize(directory, **kwargs):
            return initialize_result_bundle(directory, **{**kwargs, **FIXTURE_PROTOCOL})

        monkeypatch.setattr(result_bundle, "initialize_result_bundle", initialize)
        monkeypatch.setattr(provenance, "_PROCESS_SESSION_TOKEN", "fresh-process")
        monkeypatch.setattr(plant_contract, "current_plant_identity", _plant)
        shown = []
        monkeypatch.setattr(curriculum, "display_stage_videos", shown.append)
        session = TrainingSession(tmp_path, display_inline=display_inline)
        session.runtime = Runtime()
        session.configure(
            TrainingConfig(**model.record(), behavior=target, mode="repair", run_id=run_dir.name, trunk_from="")
        )
        session.run()
        output = capsys.readouterr().out
        assert "No need to republish" in output and "Publish the run now" not in output
        assert len(calls) == 1
        assert shown == ([calls[0]["stage_dir"]] if display_inline else [])
        after = _files(run_dir)
        assert {k: v for k, v in before.items() if not k.startswith("reports/")} == {
            k: v for k, v in after.items() if not k.startswith("reports/")
        }
        assert "reports/01_hold/figures/training_curves.png" in after
        assert "reports/01_hold/media_status.json" in after
        assert any(name.startswith("reports/01_hold/replays/") for name in after)
        assert "reports/summary.md" in after and "reports/index.json" in after
        report = validate_result_bundle(run_dir, require_complete=False, require_publishable=True)
        assert report["status"] == ("canonical-valid" if status == "complete" else "canonical-partial")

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
        # The chain loop halted after hold's FAILED verdict, so locomote was never trained: the publisher's walk.
        calls = _stub_regenerate(monkeypatch)
        run_dir = _run_dir(tmp_path, VELOCIRAPTOR_MONGOLIENSIS)
        configs = _judged_run(run_dir, VELOCIRAPTOR_MONGOLIENSIS, (1,), failed=(1,))
        hold = run_dir / stage_dirname(VELOCIRAPTOR_MONGOLIENSIS, 1)
        namespace = _repair_namespace(run_dir, "locomote", configs)
        exec(compile(_repair_cell(), "sb3_repair", "exec"), namespace)
        printed = capsys.readouterr().out
        assert [call["stage_dir"] for call in calls] == [hold], "the publisher publishes nothing below a failure"
        assert (
            "locomote" not in printed and "Publish the run now. Select publish mode and keep the same RUN_ID" in printed
        )
        _publish(namespace)
        assert read_bundle_status(run_dir) == "failed"

    def test_a_verdict_the_publish_cell_would_leave_out_is_said_and_nothing_is_written(
        self, tmp_path, monkeypatch, capsys
    ):
        # A locomote verdict below hold's FAILED one (the manual cell writes such a verdict): the publisher
        # refuses the run, so the repair step writes no media it could not declare.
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
        assert (
            "Regenerated the media of hold. Publish the run now. Select publish mode and keep the same RUN_ID"
            in printed
        )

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
            "retry the repair on a runtime whose setup render check passes"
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
            "the renderer, so repair fails the same way on any runtime until that cause is fixed."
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
            "WARNING: hold was not regenerated (above): fix the cause its warning names, then retry the repair."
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
        assert "fix the cause its warning names, then retry the repair" in printed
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
