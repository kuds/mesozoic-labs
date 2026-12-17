"""Tests for the stage artifact layout and its local-staging publish."""

from __future__ import annotations

from pathlib import Path

import pytest

from environments.shared.model_id import ModelId
from environments.shared.reporting import stage_layout


def _touch(path: Path, content: bytes = b"x") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    return path


class TestDirectoryAccessors:
    def test_marked_run_routes_only_generated_artifacts_to_reports(self, tmp_path):
        stage = tmp_path / "01_hold"
        stage.mkdir()
        _touch(stage / "evaluation_selected.csv")
        _touch(stage / "old.mp4")
        _touch(tmp_path / "provenance.json", b'{"report_layout": "run/v1"}')
        root = tmp_path / "reports" / stage.name
        assert stage_layout.figures_dir(stage) == root / "figures"
        assert stage_layout.replays_dir(stage) == root / "replays"
        assert stage_layout.training_history_dir(stage) == root / "figures" / "training_history"
        assert not root.exists()
        with stage_layout.staged_artifacts(stage) as staging:
            _touch(stage_layout.training_history_dir(staging) / "training_history.json")
            _touch(stage_layout.replays_dir(staging) / "new.mp4")
        assert (root / "figures/training_history/training_history.json").is_file()
        assert list(stage_layout.iter_replay_files(stage)) == [root / "replays/new.mp4"]
        assert {path.name for path in stage.iterdir()} == {"evaluation_selected.csv", "old.mp4"}

    def test_a_reports_folder_alone_cannot_change_an_older_run(self, tmp_path):
        stage = tmp_path / "01_hold"
        _touch(tmp_path / "provenance.json", b'{"run_id": "older"}')
        _touch(tmp_path / "reports" / stage.name / "replays/new.mp4")
        original = _touch(stage / "replays/original.mp4")
        assert stage_layout.reports_dir(stage) == stage
        assert list(stage_layout.iter_replay_files(stage)) == [original]

    def test_dirs_are_not_created_unless_asked(self, tmp_path):
        assert stage_layout.figures_dir(tmp_path) == tmp_path / "figures"
        assert stage_layout.replays_dir(tmp_path) == tmp_path / "replays"
        assert not (tmp_path / "figures").exists()
        assert not (tmp_path / "replays").exists()

    def test_create_makes_the_directory(self, tmp_path):
        assert stage_layout.figures_dir(tmp_path, create=True).is_dir()
        assert stage_layout.replays_dir(tmp_path, create=True).is_dir()

    def test_the_training_history_lives_in_its_own_directory_under_figures(self, tmp_path):
        history = stage_layout.training_history_dir(tmp_path)
        assert history == tmp_path / "figures" / "training_history"
        assert not history.exists()
        assert stage_layout.training_history_dir(tmp_path, create=True).is_dir()


class TestIterReplayFiles:
    def test_finds_nested_videos_and_stance_csvs(self, tmp_path):
        _touch(tmp_path / "replays" / "tyrannosaurus_rex_anatomical_ppo_stage1_best.mp4")
        _touch(tmp_path / "replays" / "tyrannosaurus_rex_anatomical_ppo_stage1_best_side.mp4")
        _touch(tmp_path / "replays" / "tyrannosaurus_rex_anatomical_ppo_stage1_best_stance.csv")
        names = {p.name for p in stage_layout.iter_replay_files(tmp_path)}
        assert names == {
            "tyrannosaurus_rex_anatomical_ppo_stage1_best.mp4",
            "tyrannosaurus_rex_anatomical_ppo_stage1_best_side.mp4",
            "tyrannosaurus_rex_anatomical_ppo_stage1_best_stance.csv",
        }

    def test_legacy_flat_layout_excludes_the_publication_evidence_csvs(self, tmp_path):
        # A legacy stage root holds the replays beside evaluation_*.csv. Those
        # are the result-bundle evidence files, not replay artifacts; sweeping
        # them in here would list them as replay artifacts and imply they moved.
        _touch(tmp_path / "tyrannosaurus_rex_anatomical_ppo_stage1_best.mp4")
        _touch(tmp_path / "tyrannosaurus_rex_anatomical_ppo_stage1_best_stance.csv")
        _touch(tmp_path / "evaluation_selected.csv")
        _touch(tmp_path / "evaluation_final.csv")
        names = {p.name for p in stage_layout.iter_replay_files(tmp_path)}
        assert names == {
            "tyrannosaurus_rex_anatomical_ppo_stage1_best.mp4",
            "tyrannosaurus_rex_anatomical_ppo_stage1_best_stance.csv",
        }

    def test_a_nested_replay_shadows_its_legacy_twin(self, tmp_path):
        _touch(tmp_path / "tyrannosaurus_rex_anatomical_ppo_stage1_best.mp4")
        _touch(tmp_path / "replays" / "tyrannosaurus_rex_anatomical_ppo_stage1_best.mp4")
        found = list(stage_layout.iter_replay_files(tmp_path))
        assert len(found) == 1
        assert found[0].parent.name == "replays"


class TestPublishTree:
    def test_preserves_relative_paths(self, tmp_path):
        source = tmp_path / "staging"
        destination = tmp_path / "stage1"
        _touch(source / "figures" / "training_curves.png", b"png-bytes")
        _touch(source / "replays" / "best.mp4", b"mp4-bytes")

        count, total = stage_layout.publish_tree(source, destination)

        assert count == 2
        assert total == len(b"png-bytes") + len(b"mp4-bytes")
        assert (destination / "figures" / "training_curves.png").read_bytes() == b"png-bytes"
        assert (destination / "replays" / "best.mp4").read_bytes() == b"mp4-bytes"

    def test_missing_source_is_not_an_error(self, tmp_path):
        assert stage_layout.publish_tree(tmp_path / "nope", tmp_path / "out") == (0, 0)

    def test_one_unreadable_artifact_does_not_sink_the_rest(self, tmp_path, monkeypatch):
        source = tmp_path / "staging"
        destination = tmp_path / "stage1"
        _touch(source / "figures" / "a.png", b"aa")
        _touch(source / "figures" / "b.png", b"bb")

        from environments.shared import file_io

        real_copy = file_io.atomic_copy

        def flaky_copy(src, dst):
            if Path(src).name == "a.png":
                raise OSError("simulated Drive hiccup")
            real_copy(src, dst)

        monkeypatch.setattr(file_io, "atomic_copy", flaky_copy)

        count, _ = stage_layout.publish_tree(source, destination)

        assert count == 1
        assert not (destination / "figures" / "a.png").exists()
        assert (destination / "figures" / "b.png").read_bytes() == b"bb"


class TestStagedArtifacts:
    def test_the_report_directory_is_rechecked_after_rendering(self, tmp_path):
        stage = tmp_path / "01_hold"
        stage.mkdir()
        _touch(tmp_path / "provenance.json", b'{"report_layout": "run/v1"}')
        publication = stage_layout.Publication()
        with stage_layout.staged_artifacts(stage, publication=publication) as staging:
            _touch(staging / "figures" / "page.png")
            (tmp_path / "reports").mkdir()
            (tmp_path / "reports" / stage.name).symlink_to(stage, target_is_directory=True)
        assert not (stage / "figures").exists()
        assert publication.failed and not publication.files

    @pytest.mark.parametrize("subdir", ["replays", "figures", "figures/training_history"])
    def test_a_symlink_cannot_redirect_a_copy_into_the_stage(self, tmp_path, subdir):
        stage = tmp_path / "01_hold"
        stage.mkdir()
        _touch(tmp_path / "provenance.json", b'{"report_layout": "run/v1"}')
        link = tmp_path / "reports" / stage.name / subdir
        link.parent.mkdir(parents=True)
        link.symlink_to(stage, target_is_directory=True)
        evidence = _touch(stage / "evidence.csv", b"original")
        publication = stage_layout.Publication()
        with stage_layout.staged_artifacts(stage, publication=publication) as staging:
            _touch(staging / subdir / "evidence.csv", b"changed")
        assert publication.files == []
        assert publication.failed == [f"{subdir}/evidence.csv"]
        assert evidence.read_bytes() == b"original"

    def test_writes_land_in_the_stage_dir_on_exit(self, tmp_path):
        stage_dir = tmp_path / "stage1"
        stage_dir.mkdir()

        with stage_layout.staged_artifacts(stage_dir) as staging:
            assert staging != stage_dir, "artifacts must render off the Drive mount"
            _touch(stage_layout.figures_dir(staging, create=True) / "training_curves.png", b"fig")
            # Nothing is published until the block exits.
            assert not (stage_dir / "figures").exists()

        assert (stage_dir / "figures" / "training_curves.png").read_bytes() == b"fig"

    def test_the_scratch_directory_is_removed(self, tmp_path):
        stage_dir = tmp_path / "stage1"
        with stage_layout.staged_artifacts(stage_dir) as staging:
            captured = staging
        assert not captured.exists()

    def test_artifacts_that_rendered_survive_a_later_failure(self, tmp_path):
        # generate_stage_artifacts records the best replay, then the final one.
        # A plant mismatch on the second must not discard the first.
        stage_dir = tmp_path / "stage1"
        with pytest.raises(RuntimeError):
            with stage_layout.staged_artifacts(stage_dir) as staging:
                _touch(stage_layout.replays_dir(staging, create=True) / "best.mp4", b"ok")
                raise RuntimeError("plant identity mismatch on the final checkpoint")
        assert (stage_dir / "replays" / "best.mp4").read_bytes() == b"ok"

    def test_disabled_writes_straight_through(self, tmp_path):
        stage_dir = tmp_path / "stage1"
        with stage_layout.staged_artifacts(stage_dir, enabled=False) as staging:
            assert staging == stage_dir
            _touch(stage_layout.figures_dir(staging, create=True) / "training_curves.png", b"fig")
        assert (stage_dir / "figures" / "training_curves.png").read_bytes() == b"fig"

    def test_a_publish_failure_does_not_propagate(self, tmp_path, monkeypatch):
        # Losing the diagnostics must never cost a completed run its result.
        monkeypatch.setattr(
            stage_layout,
            "publish_tree",
            lambda *a, **k: (_ for _ in ()).throw(OSError("Drive unmounted")),
        )
        with stage_layout.staged_artifacts(tmp_path / "stage1") as staging:
            _touch(staging / "figures" / "x.png")


class TestGenerateStageArtifactsLayout:
    """End-to-end: the artifact generator writes the nested layout."""

    def _run(self, tmp_path, video_side_effect=None):
        from unittest.mock import MagicMock, patch

        import numpy as np

        from environments.shared.plant_contract import attach_plant_identity, current_plant_identity
        from environments.shared.reporting import generate_stage_artifacts

        model_dir = tmp_path / "models"
        model_dir.mkdir()
        for name in ("best_model.zip", "best_model_vecnorm.pkl", "stage1_final.zip", "stage1_final_vecnorm.pkl"):
            (model_dir / name).write_bytes(b"fake")
        np.savez(
            str(tmp_path / "evaluations.npz"),
            results=np.array([[10.0, 12.0], [20.0, 22.0]]),
            ep_lengths=np.array([[100, 110], [200, 210]]),
            timesteps=np.array([50000, 100000]),
        )

        species_cfg = MagicMock()
        species_cfg.model_id = ModelId("velociraptor_mongoliensis", "anatomical")
        species_cfg.env_class = MagicMock

        fake_model = MagicMock()
        attach_plant_identity(
            fake_model,
            current_plant_identity(ModelId("velociraptor_mongoliensis", "anatomical"), verify_generated=False),
        )
        algorithm = MagicMock()
        algorithm.load.return_value = fake_model

        captured: list[Path] = []

        def fake_record(*args, **kwargs):
            output_dir = Path(kwargs["output_dir"])
            output_dir.mkdir(parents=True, exist_ok=True)
            label = kwargs["label"]
            captured.append(output_dir)
            # Fail before writing, the way a recorder that rejects the
            # checkpoint's plant identity does: no partial file is produced.
            if video_side_effect is not None:
                video_side_effect(label)
            (output_dir / f"velociraptor_mongoliensis_anatomical_ppo_stage1_{label}.mp4").write_bytes(b"mp4")

        with (
            patch("environments.shared.policy_loading._ensure_sb3", return_value={"PPO": algorithm, "SAC": algorithm}),
            patch("environments.shared.evaluation.record_stage_video", side_effect=fake_record),
        ):
            generate_stage_artifacts(
                species_cfg=species_cfg,
                stage_config={
                    "name": "Balance",
                    "description": "Stand up",
                    "env_kwargs": {"sim_dt": 0.01},
                    "ppo_kwargs": {},
                },
                stage=1,
                algorithm="ppo",
                stage_dir=tmp_path,
                seed=42,
                timesteps=100_000,
            )
        return captured

    def test_replays_and_figures_land_in_their_subdirectories(self, tmp_path):
        pytest.importorskip("matplotlib")
        captured = self._run(tmp_path)

        # Replays are rendered off the stage directory, then published into it.
        assert captured and all(d != tmp_path for d in captured), "replays must render off the Drive mount"
        assert sorted(p.name for p in (tmp_path / "replays").iterdir()) == [
            "velociraptor_mongoliensis_anatomical_ppo_stage1_final.mp4",
            "velociraptor_mongoliensis_anatomical_ppo_stage1_selected.mp4",
        ]
        assert (tmp_path / "figures" / "training_curves.png").is_file()

        # Nothing renderable is left loose in the stage root.
        assert not list(tmp_path.glob("*.mp4"))
        assert not list(tmp_path.glob("*.png"))

        # The unchanged artifacts stay exactly where their readers expect them.
        assert (tmp_path / "stage_summary.txt").is_file()
        assert (tmp_path / "evaluations.npz").is_file()

    def test_the_training_history_is_published_under_figures(self, tmp_path):
        """With a ledger, the stage-end training history lands in ``figures/training_history/`` and nowhere else."""
        pytest.importorskip("matplotlib")
        (tmp_path / "eval_episodes.csv").write_text(
            "evaluation,timesteps,episode,return,length\n0,50000,0,10.0,1000\n1,100000,0,20.0,1000\n",
            encoding="utf-8",
        )
        self._run(tmp_path)

        history = stage_layout.training_history_dir(tmp_path)
        assert (history / "training_history.html").is_file()
        assert (history / "training_history.json").is_file()
        assert (history / "01_outcomes.png").is_file()
        # The figures' flat list keeps its own files; the pages are not loose in it or in the stage root.
        assert not list(stage_layout.figures_dir(tmp_path).glob("0*_*.png"))
        assert not list(tmp_path.glob("*.png")) and not list(tmp_path.glob("*.html"))
        assert not list(tmp_path.glob("training_history*"))
        assert sorted(p.name for p in (tmp_path / "replays").iterdir()) == [
            "velociraptor_mongoliensis_anatomical_ppo_stage1_final.mp4",
            "velociraptor_mongoliensis_anatomical_ppo_stage1_selected.mp4",
        ]

    def test_the_selected_replay_survives_a_failure_on_the_final_one(self, tmp_path):
        def blow_up_on_final(label):
            if label == "final":
                raise RuntimeError("plant identity mismatch")

        self._run(tmp_path, video_side_effect=blow_up_on_final)
        published = sorted(p.name for p in (tmp_path / "replays").iterdir())
        assert published == ["velociraptor_mongoliensis_anatomical_ppo_stage1_selected.mp4"]


class TestSelectedCheckpointReplay:
    """The replay must show the checkpoint the evidence CSV is evidence for.

    `evaluation_selected.csv`, the next-stage handoff, and the hold gate
    report all resolve through `_select_handoff_checkpoint`, which prefers
    the risk-adjusted `robust_best_model`. The replay used to hardcode
    `best_model`, so on any run carrying both the video and the evidence in
    one folder described different policies.
    """

    def _run(self, tmp_path, present):
        from unittest.mock import MagicMock, patch

        import numpy as np

        from environments.shared.plant_contract import attach_plant_identity, current_plant_identity
        from environments.shared.reporting import generate_stage_artifacts

        model_dir = tmp_path / "models"
        model_dir.mkdir()
        for name in present:
            (model_dir / name).write_bytes(b"fake")
        np.savez(
            str(tmp_path / "evaluations.npz"),
            results=np.array([[10.0, 12.0]]),
            ep_lengths=np.array([[100, 110]]),
            timesteps=np.array([50000]),
        )

        species_cfg = MagicMock()
        species_cfg.model_id = ModelId("velociraptor_mongoliensis", "anatomical")
        species_cfg.env_class = MagicMock

        fake_model = MagicMock()
        attach_plant_identity(
            fake_model,
            current_plant_identity(ModelId("velociraptor_mongoliensis", "anatomical"), verify_generated=False),
        )
        algorithm = MagicMock()
        algorithm.load.return_value = fake_model

        with (
            patch("environments.shared.policy_loading._ensure_sb3", return_value={"PPO": algorithm, "SAC": algorithm}),
            patch("environments.shared.evaluation.record_stage_video") as video,
        ):
            generate_stage_artifacts(
                species_cfg=species_cfg,
                stage_config={
                    "name": "Balance",
                    "description": "Stand up",
                    "env_kwargs": {"sim_dt": 0.01},
                    "ppo_kwargs": {},
                },
                stage=1,
                algorithm="ppo",
                stage_dir=tmp_path,
                seed=42,
                timesteps=100_000,
                generate_graphs=False,
            )
        calls = {c.kwargs["label"]: c.kwargs for c in video.call_args_list}
        return calls, algorithm

    ALL = (
        "best_model.zip",
        "best_model_vecnorm.pkl",
        "robust_best_model.zip",
        "robust_best_model_vecnorm.pkl",
        "stage1_final.zip",
        "stage1_final_vecnorm.pkl",
    )

    def test_replays_the_risk_adjusted_checkpoint_when_both_exist(self, tmp_path):
        calls, algorithm = self._run(tmp_path, self.ALL)

        assert set(calls) == {"selected", "final"}
        assert calls["selected"]["vecnorm_path"].endswith("robust_best_model_vecnorm.pkl")
        loaded = [str(c.args[0]) for c in algorithm.load.call_args_list]
        assert any(path.endswith("robust_best_model") for path in loaded)
        assert not any(path.endswith("/best_model") for path in loaded)

    def test_falls_back_to_best_model_when_no_robust_checkpoint(self, tmp_path):
        present = [n for n in self.ALL if not n.startswith("robust_")]
        calls, _ = self._run(tmp_path, present)

        assert set(calls) == {"selected", "final"}
        assert calls["selected"]["vecnorm_path"].endswith("best_model_vecnorm.pkl")

    def test_falls_back_when_the_robust_checkpoint_lacks_its_vecnorm(self, tmp_path):
        # A hybrid — robust weights with best_model's statistics — is a third
        # policy that is neither. The selector skips the incomplete candidate.
        present = [n for n in self.ALL if n != "robust_best_model_vecnorm.pkl"]
        calls, _ = self._run(tmp_path, present)

        assert calls["selected"]["vecnorm_path"].endswith("best_model_vecnorm.pkl")

    def test_skips_the_replay_when_no_candidate_has_its_vecnorm(self, tmp_path):
        # Replaying on unnormalised observations shows a different policy;
        # footage that misrepresents the checkpoint is worse than none.
        present = ("best_model.zip", "robust_best_model.zip", "stage1_final.zip", "stage1_final_vecnorm.pkl")
        calls, _ = self._run(tmp_path, present)

        assert set(calls) == {"final"}

    def test_skips_the_final_replay_when_its_own_vecnorm_is_missing(self, tmp_path, caplog):
        present = [name for name in self.ALL if name != "stage1_final_vecnorm.pkl"]
        calls, _ = self._run(tmp_path, present)

        assert set(calls) == {"selected"}
        assert "final-checkpoint replay skipped" in caplog.text
        assert "would show a different policy" in caplog.text


class TestRecordedModelPathFollowsTheSelector:
    """`stage_results["model_path"]` must name the checkpoint the replay shows.

    `build_stage_results_from_eval_data` feeds the gate backfill tool, where
    nothing else re-derives the path.
    """

    def _results(self, tmp_path, present):
        import numpy as np

        from environments.shared.reporting import build_stage_results_from_eval_data

        model_dir = tmp_path / "models"
        model_dir.mkdir()
        for name in present:
            (model_dir / name).write_bytes(b"fake")
        np.savez(
            str(tmp_path / "evaluations.npz"),
            results=np.array([[1.0, 2.0]]),
            ep_lengths=np.array([[10, 20]]),
            timesteps=np.array([100]),
        )
        return build_stage_results_from_eval_data(
            tmp_path,
            1,
            {"name": "Balance", "description": "d", "env_kwargs": {"sim_dt": 0.01}},
            timesteps=1000,
        )

    def test_records_the_risk_adjusted_checkpoint(self, tmp_path):
        results = self._results(
            tmp_path,
            ("best_model.zip", "best_model_vecnorm.pkl", "robust_best_model.zip", "robust_best_model_vecnorm.pkl"),
        )
        assert results["model_path"].endswith("robust_best_model")
        assert results["vecnorm_path"].endswith("robust_best_model_vecnorm.pkl")

    def test_records_best_model_when_that_is_the_selection(self, tmp_path):
        results = self._results(tmp_path, ("best_model.zip", "best_model_vecnorm.pkl"))
        assert results["model_path"].endswith("best_model")
        assert results["vecnorm_path"].endswith("best_model_vecnorm.pkl")

    def test_still_describes_a_run_with_no_complete_checkpoint(self, tmp_path):
        # Descriptive, not a loader: an empty path would lose information the
        # caller can check for itself.
        results = self._results(tmp_path, ())
        assert results["model_path"].endswith("best_model")


class TestAccessorsNeverYieldDirectories:
    """Both layouts must behave the same way.

    The nested branch guarded ``is_file()`` and the legacy one did not, so a
    directory whose name ended in ``.mp4`` was yielded for one layout but not
    the other.
    """

    def test_a_directory_named_like_a_replay_is_not_yielded(self, tmp_path):
        (tmp_path / "weird.mp4").mkdir()
        (tmp_path / "weird_stance.csv").mkdir()
        _touch(tmp_path / "real.mp4")
        found = list(stage_layout.iter_replay_files(tmp_path))
        assert [p.name for p in found] == ["real.mp4"]
        assert all(p.is_file() for p in found)

    def test_the_nested_layout_agrees(self, tmp_path):
        (tmp_path / "replays").mkdir()
        (tmp_path / "replays" / "weird.mp4").mkdir()
        _touch(tmp_path / "replays" / "real.mp4")
        found = list(stage_layout.iter_replay_files(tmp_path))
        assert [p.name for p in found] == ["real.mp4"]
