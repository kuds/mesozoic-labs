"""Wiring pins for train_base's shared setup helpers.

* CO5 -- TensorBoard local-buffering was keyed on ``/gcs/`` only, so on
  Colab + Drive the event files streamed straight to the FUSE mount and a
  hard runtime reclaim lost the un-uploaded tail of the stage's logs.  Any
  remote mount (:func:`_is_remote_mount_path`) must now get the same
  buffer + periodic-sync treatment.
* TC9 -- the budget-anchored advisories (never-beaten-baseline warning,
  collapse warm-up sanity log) re-read the TOML budget instead of the total
  the session actually trains to, so a ``--timesteps`` override or a
  shortened resume mis-timed or suppressed them.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import pytest

from environments.shared.curriculum import early_stopping
from environments.shared.model_id import ModelId
from environments.shared.tb_sync import PeriodicTbSyncCallback
from environments.shared.train_base import _build_core_callbacks, _prepare_alg_kwargs

from .tiny_env_helpers import tiny_env_class

TYRANNOSAURUS_REX = ModelId("tyrannosaurus_rex", "anatomical")

_CONFIG = {
    "ppo_kwargs": {"learning_rate": 3e-4, "batch_size": 64, "clip_range": 0.2},
    "sac_kwargs": {"learning_rate": 1e-3, "batch_size": 256},
}


class TestRemoteMountTensorBoardBuffering:
    @pytest.mark.parametrize("mount", ["/content/drive/MyDrive/runs/run1", "/gdrive/MyDrive/run1", "/gcs/bucket/run1"])
    def test_every_remote_mount_buffers_locally(self, mount):
        kwargs, local_tb, remote_tb = _prepare_alg_kwargs(_CONFIG, "ppo", 1, Path(mount), True)
        assert local_tb is not None and local_tb.exists()
        assert kwargs["tensorboard_log"] == str(local_tb)
        assert remote_tb == Path(mount) / "tensorboard"

    def test_a_local_path_streams_in_place(self, tmp_path):
        kwargs, local_tb, _ = _prepare_alg_kwargs(_CONFIG, "ppo", 1, tmp_path, True)
        assert local_tb is None
        assert kwargs["tensorboard_log"] == str(tmp_path / "tensorboard")

    def test_drive_buffer_gets_the_periodic_sync_on_the_checkpoint_cadence(self, tmp_path):
        """The same treatment GCS gets: buffer dir in, PeriodicTbSyncCallback out."""
        _, local_tb, remote_tb = _prepare_alg_kwargs(_CONFIG, "ppo", 1, Path("/content/drive/MyDrive/run1"), True)
        callbacks = _build(tmp_path, {"curriculum_kwargs": {"min_avg_reward": 1.0}}, local_tb, remote_tb)
        sync = next(cb for cb in callbacks if isinstance(cb, PeriodicTbSyncCallback))
        assert sync.local_tb_dir == local_tb
        assert Path(sync.gcs_tb_path) == remote_tb
        assert sync.sync_freq == 100


class TestRemoteMountPathResolution:
    """The mount test resolves the path first: a relative path given from the
    mount's parent, or a symlink into the mount, lands on the mount all the
    same, and a prefix test on the unresolved text let both stream straight
    to it (review follow-up on CO5)."""

    @pytest.fixture
    def mount(self, tmp_path, monkeypatch):
        from environments.shared import train_base

        root = tmp_path / "content" / "drive"
        (root / "MyDrive").mkdir(parents=True)
        monkeypatch.setattr(train_base, "_REMOTE_MOUNT_ROOTS", (str(root),))
        return root

    def test_a_relative_path_under_the_mount_is_remote(self, mount, monkeypatch):
        from environments.shared.train_base import _is_remote_mount_path

        monkeypatch.chdir(mount.parent)
        assert _is_remote_mount_path("drive/MyDrive/runs/run1")
        assert _is_remote_mount_path(Path("drive") / "MyDrive")

    def test_a_symlink_into_the_mount_is_remote(self, mount, tmp_path):
        from environments.shared.train_base import _is_remote_mount_path

        link = tmp_path / "runs"
        link.symlink_to(mount / "MyDrive", target_is_directory=True)
        assert _is_remote_mount_path(link / "run1")

    def test_a_local_path_and_a_uri_are_judged_as_before(self, mount, tmp_path):
        from environments.shared.train_base import _is_remote_mount_path

        assert not _is_remote_mount_path(tmp_path / "local" / "run1")
        assert _is_remote_mount_path("/gcs/bucket/run1")
        # A URI is not a filesystem write target: tested as given, never resolved.
        assert not _is_remote_mount_path("gs://bucket/run1")


class TestBufferedResumeContinuesTheRemoteRun:
    """A resume on a fresh runtime must keep writing to the mount's latest
    TensorBoard run directory, not start a PPO_0 beside the pre-crash PPO_1."""

    def test_remote_run_dirs_are_mirrored_into_the_buffer(self, tmp_path):
        from environments.shared.tb_sync import _mirror_remote_run_dirs

        remote = tmp_path / "remote" / "tensorboard"
        (remote / "PPO_1").mkdir(parents=True)
        (remote / "PPO_1" / "events.out.tfevents.1").write_bytes(b"x")
        (remote / "notes.txt").write_text("not a run dir")
        local = tmp_path / "buffer"
        local.mkdir()

        assert _mirror_remote_run_dirs(local, remote) == ["PPO_1"]
        assert (local / "PPO_1").is_dir()
        assert not any((local / "PPO_1").iterdir()), "only the NAME is mirrored, never the event files"
        assert _mirror_remote_run_dirs(local, tmp_path / "missing") == []

    def test_sb3_numbering_continues_from_the_mirrored_names(self, tmp_path):
        pytest.importorskip("stable_baselines3")
        from stable_baselines3.common.utils import configure_logger

        from environments.shared.tb_sync import _mirror_remote_run_dirs

        remote = tmp_path / "remote" / "tensorboard"
        (remote / "PPO_1").mkdir(parents=True)
        empty = tmp_path / "empty-buffer"
        empty.mkdir()
        mirrored = tmp_path / "mirrored-buffer"
        mirrored.mkdir()
        _mirror_remote_run_dirs(mirrored, remote)

        assert Path(configure_logger(0, str(empty), "PPO", reset_num_timesteps=False).dir).name == "PPO_0"
        assert Path(configure_logger(0, str(mirrored), "PPO", reset_num_timesteps=False).dir).name == "PPO_1"

    def test_prepare_alg_kwargs_mirrors_before_handing_the_buffer_to_sb3(self, tmp_path, monkeypatch):
        from environments.shared import train_base

        remote_root = tmp_path / "content" / "drive" / "MyDrive" / "run1"
        (remote_root / "tensorboard" / "PPO_1").mkdir(parents=True)
        monkeypatch.setattr(train_base, "_REMOTE_MOUNT_ROOTS", (str(tmp_path / "content" / "drive"),))

        kwargs, local_tb, remote_tb = _prepare_alg_kwargs(_CONFIG, "ppo", 1, remote_root, True)
        assert remote_tb == remote_root / "tensorboard"
        assert (Path(kwargs["tensorboard_log"]) / "PPO_1").is_dir()
        assert local_tb is not None and local_tb == Path(kwargs["tensorboard_log"])


class TestPostEvalEpisodesRejectsNegatives:
    def test_train_base_rejects_a_negative_count(self):
        from environments.shared.train_base import _validate_post_eval_episodes

        _validate_post_eval_episodes(None)
        _validate_post_eval_episodes(0)
        with pytest.raises(ValueError, match="non-negative"):
            _validate_post_eval_episodes(-1)

    def test_the_cli_type_rejects_a_negative_count(self):
        import argparse

        from environments.shared.cli import _non_negative_int

        assert _non_negative_int("0") == 0
        assert _non_negative_int("12") == 12
        with pytest.raises(argparse.ArgumentTypeError):
            _non_negative_int("-1")
        with pytest.raises(argparse.ArgumentTypeError):
            _non_negative_int("three")

    def test_train_refuses_before_doing_any_work(self, tmp_path):
        from environments.shared import train_base

        with pytest.raises(ValueError, match="post_eval_episodes"):
            train_base.train(
                species_cfg=None,
                stage_configs={},
                stage=1,
                total_timesteps=10,
                output_dir=str(tmp_path),
                post_eval_episodes=-1,
            )

    @pytest.mark.parametrize(
        ("retired", "pointer"),
        [
            ("stance", "'stance' was renamed to 'hold' (decision D-D82); use 'hold'"),
            ("locomotion", "'locomotion' was renamed to 'locomote' (decision D-D82); use 'locomote'"),
            ("recovery", "'recovery' was renamed to 'recover' (decision D-D82); use 'recover'"),
        ],
    )
    def test_train_refuses_a_retired_stage_id_before_indexing(self, tmp_path, retired, pointer):
        """Decision D-D82 (5): a retired stage id (the real D-D82 entries) names its replacement, with ``by_id``'s
        text, rather than failing as a bare ``KeyError`` on the stage configs."""
        from types import SimpleNamespace

        from environments.shared import train_base
        from environments.shared.stage_manifest import StageManifestError

        output_dir = tmp_path / "stage"
        with pytest.raises(StageManifestError) as excinfo:
            train_base.train(
                species_cfg=SimpleNamespace(model_id=TYRANNOSAURUS_REX),
                stage_configs={},
                stage=retired,
                total_timesteps=10,
                output_dir=str(output_dir),
            )
        assert str(excinfo.value) == f"{TYRANNOSAURUS_REX} has no stage {retired!r}: {pointer}"
        assert list(tmp_path.iterdir()) == []

    @pytest.mark.parametrize(
        ("curriculum", "message"),
        [
            (
                {"gate_kind": "stance_quality/v2"},
                "stage 1: gate_kind 'stance_quality/v2' was renamed to 'hold_quality/v2' (decision D-D82); "
                "use 'hold_quality/v2' (no reader accepts both names, so a frozen record declaring the old one cannot "
                "be re-judged: retrain the stage).",
            ),
            ({"gate_kind": "task_success/v1"}, "stage 1: gate_kind 'task_success/v1' was removed with the hunt"),
            (
                {"min_success_rate": 0.5},
                "stage 1: [curriculum] key 'min_success_rate' was removed with the hunt",
            ),
        ],
        ids=["renamed-kind", "removed-kind", "removed-key"],
    )
    def test_train_refuses_a_retired_or_renamed_gate_declaration_before_anything_is_built(
        self, tmp_path, monkeypatch, curriculum, message
    ):
        """A stage config declaring a renamed gate name (decision D-D82 (5); the real D-D82 entry here) or a removed
        one (decision D-D59) is refused before the plant identity, the task fingerprint or the stage directory: the
        post-stage judge would refuse it only after the whole budget."""
        from types import SimpleNamespace

        from environments.shared import train_base
        from environments.shared.curriculum.gate_schema import GateSchemaError

        def built(*args, **kwargs):
            raise AssertionError("train() built something before refusing the gate declaration")

        monkeypatch.setattr(train_base, "current_plant_identity", built)
        with pytest.raises(GateSchemaError) as excinfo:
            train_base.train(
                species_cfg=SimpleNamespace(model_id=TYRANNOSAURUS_REX),
                stage_configs={1: {"env_kwargs": {}, "ppo_kwargs": {}, "curriculum_kwargs": curriculum}},
                stage=1,
                total_timesteps=10,
                output_dir=str(tmp_path / "stage"),
            )
        assert str(excinfo.value).startswith(message)
        assert list(tmp_path.iterdir()) == []


class TestAdvisoriesAnchorOnTheActualBudget:
    def test_collapse_warmup_sanity_log_uses_the_passed_total(self, monkeypatch, caplog):
        monkeypatch.setattr(early_stopping, "EvalCollapseEarlyStopCallback", lambda **kwargs: "callback")
        toml = {"collapse_peak_warmup_timesteps": 5_000_000, "timesteps": 10_000_000, "collapse_peak_floor": 1.0}

        with caplog.at_level(logging.WARNING, logger=early_stopping.logger.name):
            # TOML says 10M (warm-up reachable); this session trains 4M.
            early_stopping.build_eval_collapse_early_stop_callback(None, toml, total_timesteps=4_000_000)
        assert any("disabled for the whole run" in r.message for r in caplog.records)

        caplog.clear()
        with caplog.at_level(logging.WARNING, logger=early_stopping.logger.name):
            # TOML says 1M (warm-up past it); this session trains 10M.
            early_stopping.build_eval_collapse_early_stop_callback(
                None, {**toml, "timesteps": 1_000_000}, total_timesteps=10_000_000
            )
        assert not any("disabled for the whole run" in r.message for r in caplog.records)

    def test_core_callbacks_thread_the_total_to_both_advisories(self, tmp_path, caplog):
        from environments.shared.curriculum import BaselineProgressCallback

        run_dir = tmp_path
        (run_dir / "zero_action_baseline.json").write_text(
            json.dumps({"results": {"tyrannosaurus_rex": {"anatomical": {"reward_mean": 3271.77, "episodes": 40}}}}),
            encoding="utf-8",
        )
        stage_config = {
            "curriculum_kwargs": {
                "min_avg_reward": 1.0,
                "timesteps": 10_000_000,
                "collapse_peak_warmup_timesteps": 5_000_000,
                "collapse_peak_floor": 1.0,
            }
        }
        with caplog.at_level(logging.WARNING, logger=early_stopping.logger.name):
            callbacks = _build(
                run_dir / "01_hold", stage_config, None, None, model_id=TYRANNOSAURUS_REX, total=2_000_000
            )

        baseline = next(cb for cb in callbacks if isinstance(cb, BaselineProgressCallback))
        assert baseline.total_timesteps == 2_000_000, "anchored on the TOML budget, not the session's"
        assert any("disabled for the whole run" in r.message for r in caplog.records), (
            "the warm-up sanity log compared against the TOML budget, not the session's"
        )

    def test_core_callbacks_hand_the_model_to_the_evaluation_for_its_pad_telemetry(self, tmp_path):
        """Without the model the evaluations record no pad field and no leg DC in gate_progress.npz."""
        from environments.shared.eval_diagnostics import StageAwareEvalCallback

        stage_config = {"curriculum_kwargs": {"min_avg_reward": 1.0}}
        for model_id in (TYRANNOSAURUS_REX, None):
            callbacks = _build(tmp_path / str(model_id), stage_config, None, None, model_id=model_id)
            (evaluation,) = [cb for cb in callbacks if isinstance(cb, StageAwareEvalCallback)]
            assert evaluation.model_id == model_id


def _build(stage_dir, stage_config, local_tb_dir, gcs_tb_path, *, model_id=None, total=None):
    pytest.importorskip("stable_baselines3")
    from stable_baselines3.common.callbacks import CheckpointCallback
    from stable_baselines3.common.vec_env import DummyVecEnv

    eval_env = DummyVecEnv([tiny_env_class()])
    try:
        callbacks, _, _ = _build_core_callbacks(
            {"CheckpointCallback": CheckpointCallback},
            eval_env,
            Path(stage_dir) / "models",
            Path(stage_dir),
            1,
            1,
            100,
            100,
            0,
            stage_config,
            local_tb_dir=local_tb_dir,
            gcs_tb_path=gcs_tb_path,
            model_id=model_id,
            total_timesteps=total,
        )
    finally:
        eval_env.close()
    return callbacks


def test_train_anchors_the_advisories_on_the_session_target():
    """TC9: train() (the notebook's trainer too, consolidation PR-14c) passes the resume-aware target it computes.

    Since cleanup CU-10b the computation and the call are in the stage body train() trains through, which
    train() hands its own budget, load and load mode (the inputs of the resume-aware target)."""
    import ast
    import inspect

    from environments.shared import train_base

    src = inspect.getsource(train_base._train_stage_body)
    call_start = src.index("_build_core_callbacks(")
    assert "total_timesteps=target_timesteps," in src[call_start:]
    assert src.index("target_timesteps = loaded_steps + total_timesteps") < call_start
    train_src = inspect.getsource(train_base.train)
    assert "_build_core_callbacks(" not in train_src
    (body,) = [
        node
        for node in ast.walk(ast.parse(train_src))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "_train_stage_body"
    ]
    passed = {keyword.arg: ast.unparse(keyword.value) for keyword in body.keywords}
    assert passed["total_timesteps"] == "total_timesteps"
    assert passed["load_path"] == "load_path" and passed["task_load_mode"] == "task_load_mode"


def test_the_notebook_binds_every_evidence_csv_to_its_checkpoint():
    """RP3, notebook side: each evaluation CSV ``reporting.evaluate_stage_checkpoints`` writes (the notebook's
    evaluation since consolidation PR-14c) records the hash of the checkpoint it rolled."""
    import ast
    import inspect

    from environments.shared.reporting import evaluate_stage_checkpoints

    tree = ast.parse(inspect.getsource(evaluate_stage_checkpoints))
    calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "save_evaluation_episodes"
    ]
    assert len(calls) == 3, "expected final, selected and selected-fallback evidence writes"
    bound = [next(kw.value for kw in call.keywords if kw.arg == "checkpoint_path") for call in calls]
    assert sum(ast.dump(path) == ast.dump(ast.parse('f"{final_path}.zip"', mode="eval").body) for path in bound) == 2
    assert sum(isinstance(path, ast.Name) and path.id == "best_model_zip" for path in bound) == 1


@pytest.mark.parametrize(("steps", "state"), [(1_040, "complete"), (800, "stopped")])
def test_live_progress_tracks_cumulative_steps_and_only_this_sessions_speed(monkeypatch, steps, state):
    pytest.importorskip("stable_baselines3")
    from types import SimpleNamespace

    from environments.shared import live_progress

    events = []
    clock = iter([1.0, 10.99, 11.0, 11.1])
    monkeypatch.setattr(live_progress, "monotonic", lambda: next(clock))
    observer = live_progress.LiveProgressCallback(events.append)
    model = SimpleNamespace(num_timesteps=500, ep_info_buffer=[])
    observer.init_callback(model)
    observer.on_training_start({"total_timesteps": 1_000}, {})
    model.ep_info_buffer = [{"r": 3.0}, {"r": 5.0}]
    for step in (600, 700, 720):
        model.num_timesteps = step
        assert observer.on_step()
    observer.finish(steps, 20.0, "hold_final.zip", interrupted=False)
    assert [row["steps"] for row in events] == [500, 700, steps]
    assert all(row["target"] == 1_000 and row["unit"] == "timesteps" for row in events)
    assert events[1]["steps_per_second"] == 20.0 and events[1]["episode_return_mean"] == 4.0
    assert events[-1]["steps_per_second"] == (steps - 500) / 20.0
    assert events[-1]["state"] == state and events[-1]["latest_checkpoint"] == "hold_final.zip"
