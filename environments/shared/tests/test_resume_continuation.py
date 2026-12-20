"""Tests for same-stage resume continuation (gap review Phase R).

The 2026-08 pipeline gap review found five compounding defects in the
resume path (``docs/reviews/RL_PIPELINE_GAP_REVIEW_2026_08.md`` §1): the SB3
step counter restarted at zero (TC1 — checkpoint renumbering let retention
delete every fresh checkpoint while keeping stale pre-crash ones), the
best-model trackers restarted at ``-inf`` (TC2 — the first post-resume eval
overwrote a better pre-crash best and truncated ``evaluations.npz``),
schedules snapped back (TC3), a warm-up marker pickled into a checkpoint
disabled entropy decay forever (EE3), and the CLI retrained the full budget
(TC4). These tests pin the fixes at their seams.
"""

import json
import pickle
import zipfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from environments.shared.cli import _default_resume_timesteps
from environments.shared.curriculum.checkpoints import (
    RobustBestModelCallback,
    handoff_candidates,
    inherit_resume_bests,
    prune_periodic_checkpoints,
    seed_resume_eval_state,
)
from environments.shared.model_id import ModelId

from .tiny_env_helpers import tiny_env_class

sb3 = pytest.importorskip("stable_baselines3")


class _FakeEvalCallback:
    """The attribute surface seed_resume_eval_state touches on EvalCallback."""

    def __init__(self, n_eval_episodes=None):
        self.best_mean_reward = -np.inf
        self.evaluations_timesteps = []
        self.evaluations_results = []
        self.evaluations_length = []
        if n_eval_episodes is not None:
            self.n_eval_episodes = n_eval_episodes


class _FakeStageAwareEvalCallback(_FakeEvalCallback):
    """Adds the StageAware parallel-series seam (seed_prior_history)."""

    def __init__(self, n_eval_episodes=None):
        super().__init__(n_eval_episodes)
        self.evaluations_unsupported_duties = []
        self.seeded_n = None

    def seed_prior_history(self, n_evals):
        self.seeded_n = n_evals
        self.evaluations_unsupported_duties.extend([] for _ in range(n_evals))


class _FakeCursorCallback:
    """A StageGatePlateauCallback-shaped consumer with an eval-count cursor."""

    def __init__(self):
        self._last_seen_n_evals = 0


def _write_prior_npz(path, results, timesteps=None, successes=None):
    payload = {
        "timesteps": np.asarray(timesteps if timesteps is not None else list(range(1, len(results) + 1))),
        "results": np.asarray(results, dtype=float),
        "ep_lengths": np.full_like(np.asarray(results, dtype=float), 1000.0),
    }
    if successes is not None:
        payload["successes"] = np.asarray(successes, dtype=float)
    np.savez(path, **payload)


def _write_best_pairs(model_dir: Path) -> None:
    for name in ("best_model", "robust_best_model"):
        for suffix in (".zip", "_vecnorm.pkl"):
            (model_dir / f"{name}{suffix}").touch()


class TestSeedResumeEvalState:
    def test_seeds_best_trackers_and_history(self, tmp_path):
        npz = tmp_path / "evaluations.npz"
        # Two prior evals: mean 2300 (std 0), then mean 900 — the pre-crash
        # best is 2300 and must survive the resume.
        _write_prior_npz(npz, [[2300.0, 2300.0], [900.0, 900.0]])
        eval_cb = _FakeEvalCallback()
        _write_best_pairs(tmp_path)
        robust = RobustBestModelCallback(eval_cb, model_dir=tmp_path)

        seeded = seed_resume_eval_state(eval_cb, [robust], npz)

        assert seeded == 2
        assert eval_cb.best_mean_reward == 2300.0
        assert len(eval_cb.evaluations_results) == 2
        assert len(eval_cb.evaluations_timesteps) == 2
        # Risk-adjusted score max over history: identical episodes ⇒ std 0.
        assert robust.best_score == 2300.0
        # The seeded history must not read as a fresh evaluation of the
        # loaded model — otherwise robust_best is overwritten at step one.
        assert robust._last_seen_n == 2

    def test_first_post_resume_eval_cannot_downgrade_best(self, tmp_path):
        npz = tmp_path / "evaluations.npz"
        _write_prior_npz(npz, [[2300.0, 2300.0]])
        eval_cb = _FakeEvalCallback()
        _write_best_pairs(tmp_path)
        robust = RobustBestModelCallback(eval_cb, model_dir=tmp_path)
        seed_resume_eval_state(eval_cb, [robust], npz)

        # Simulate SB3 appending a worse post-resume evaluation.
        eval_cb.evaluations_results.append(np.asarray([900.0, 900.0]))
        # EvalCallback's own guard: 900 < seeded best ⇒ no best_model save.
        assert 900.0 < eval_cb.best_mean_reward
        # RobustBestModelCallback sees ONE new eval and its score loses too.
        latest = eval_cb.evaluations_results[-1]
        assert len(eval_cb.evaluations_results) > robust._last_seen_n
        assert float(latest.mean() - latest.std()) < robust.best_score

    @pytest.mark.parametrize("incomplete", ["best_model", "robust_best_model"])
    def test_only_available_handoff_pairs_can_block_new_bests(self, tmp_path, incomplete):
        _write_best_pairs(tmp_path)
        (tmp_path / f"{incomplete}_vecnorm.pkl").unlink()
        record = tmp_path / "evaluations.npz"
        _write_prior_npz(record, [[100.0, 100.0]])
        eval_cb = _FakeEvalCallback()
        robust = RobustBestModelCallback(eval_cb, model_dir=tmp_path)
        assert seed_resume_eval_state(eval_cb, [robust], record) == 1
        assert eval_cb.best_mean_reward == (-np.inf if incomplete == "best_model" else 100.0)
        assert robust.best_score == (-np.inf if incomplete == "robust_best_model" else 100.0)

    def test_a_previous_runs_higher_score_cannot_prevent_the_first_local_save(self, tmp_path):
        source, destination = tmp_path / "source", tmp_path / "destination"
        source.mkdir()
        destination.mkdir()
        _write_best_pairs(source)
        record = source / "evaluations.npz"
        _write_prior_npz(record, [[100.0, 100.0]])
        callback = _FakeEvalCallback()
        robust = RobustBestModelCallback(callback, model_dir=destination)
        normalizer = SimpleNamespace(save=lambda path: Path(path).touch())
        robust.model = SimpleNamespace(
            save=lambda stem: Path(f"{stem}.zip").touch(), get_vec_normalize_env=lambda: normalizer
        )
        assert seed_resume_eval_state(callback, [robust], record) == 1
        assert callback.best_mean_reward == -np.inf and robust.best_score == -np.inf
        callback.evaluations_results.append(np.asarray([90.0, 90.0]))
        assert robust._on_step()
        assert robust.best_score == 90.0
        assert [name for name, _, _ in handoff_candidates(destination)] == ["robust_best_model"]

    @pytest.mark.parametrize("structured", [False, True])
    def test_the_checkpoint_and_its_selection_history_have_one_source(self, tmp_path, structured):
        from environments.shared.run_layout import StageLayout
        from environments.shared.train_base import _plan_resume

        source = tmp_path / "interrupted"
        if structured:
            source.mkdir()
            (source / "provenance.json").write_text(json.dumps({"artifact_layout": "stages/v1"}))
            source = source / "stages" / "01_hold"
        layout = StageLayout(source)
        layout.checkpoints.mkdir(parents=True)
        layout.training.mkdir(exist_ok=True)
        checkpoint = layout.checkpoints / "stage1_100_steps.zip"
        stats = layout.checkpoints / "stage1_vecnormalize_100_steps.pkl"
        checkpoint.touch()
        stats.touch()
        # A leftover curated copy cannot override the statistics the notebook's periodic scan selects.
        (layout.checkpoints / "stage1_100_steps_vecnorm.pkl").touch()
        _write_best_pairs(layout.checkpoints)
        evaluations = layout.training / "evaluations.npz"
        _write_prior_npz(evaluations, [[100.0, 100.0]])

        def plan_for(directory):
            return _plan_resume(
                directory,
                load_path=str(checkpoint.with_suffix("")),
                task_load_mode="resume_same_stage",
                stage_lbl="stage1",
                algorithm="ppo",
            )

        continued = plan_for(source)
        assert continued.checkpoint == checkpoint and continued.vecnorm == str(stats)
        assert continued.evaluations == evaluations
        assert continued.eligible_candidates == ("robust_best_model", "best_model")
        fresh = plan_for(tmp_path / "new")
        assert fresh.checkpoint == checkpoint and fresh.vecnorm == str(stats)
        assert fresh.evaluations is None and fresh.eligible_candidates == ()
        assert not (tmp_path / "new").exists()

    def test_successes_are_seeded_when_present(self, tmp_path):
        npz = tmp_path / "evaluations.npz"
        _write_prior_npz(npz, [[10.0, 20.0]], successes=[[1.0, 0.0]])
        eval_cb = _FakeEvalCallback()
        seed_resume_eval_state(eval_cb, [], npz)
        assert len(eval_cb.evaluations_successes) == 1

    def test_resume_never_republishes_a_fractional_step_as_an_integer(self, tmp_path, caplog):
        record = tmp_path / "evaluations.npz"
        _write_prior_npz(record, [[99], [2]], timesteps=[100.5, 200])
        source = _FakeEvalCallback()
        robust = RobustBestModelCallback(source, model_dir=tmp_path)
        _write_best_pairs(tmp_path)
        assert seed_resume_eval_state(source, [robust], record) == 0
        assert "invalid evaluation steps" in caplog.text
        assert source.evaluations_timesteps == []
        assert source.best_mean_reward == robust.best_score == -np.inf

    def test_missing_or_corrupt_record_resumes_cleanly_empty(self, tmp_path):
        eval_cb = _FakeEvalCallback()
        assert seed_resume_eval_state(eval_cb, [], tmp_path / "evaluations.npz") == 0
        assert eval_cb.best_mean_reward == -np.inf

        corrupt = tmp_path / "evaluations.npz"
        corrupt.write_bytes(b"not an npz")
        assert seed_resume_eval_state(eval_cb, [], corrupt) == 0
        assert eval_cb.best_mean_reward == -np.inf


class TestFreshResumeBests:
    @pytest.mark.parametrize("record", ["missing", "unordered", "different_panel", "malformed"])
    def test_no_import_without_a_compatible_history(self, tmp_path, record):
        from environments.shared.run_layout import StageLayout

        source = StageLayout(tmp_path / "source")
        dest = StageLayout(tmp_path / "dest")
        source.checkpoints.mkdir(parents=True)
        _write_best_pairs(source.checkpoints)
        path = source.training / "evaluations.npz"
        if record == "unordered":
            _write_prior_npz(path, [[50, 50], [90, 90]], [300, 100])
        elif record == "different_panel":
            _write_prior_npz(path, [[80]], [100])
        elif record == "malformed":
            np.savez(path, results=[[80, 80]], timesteps=[100], ep_lengths=1)
        evaluation = _FakeEvalCallback(n_eval_episodes=2)
        robust = RobustBestModelCallback(evaluation, dest.checkpoints)
        inherit_resume_bests(
            evaluation,
            [robust],
            checkpoint=source.checkpoints / "stage1_200_steps.zip",
            vecnorm=source.checkpoints / "stage1_vecnormalize_200_steps.pkl",
            destination=dest,
            max_timesteps=200,
        )
        assert robust.best_score == evaluation.best_mean_reward == -np.inf
        assert not dest.stage_dir.exists()

    def test_second_resume_protects_the_replacement_instead_of_a_missing_old_high(self, tmp_path):
        record = tmp_path / "evaluations.npz"
        # The 100-step winners were missing. The next evaluation saved both
        # roles, and a later one can beat those replacements independently.
        _write_prior_npz(record, [[200, 200], [70, 90]], [100, 200])
        _write_best_pairs(tmp_path)
        for path in tmp_path.glob("*.zip"):
            with zipfile.ZipFile(path, "w") as archive:
                archive.writestr("data", json.dumps({"num_timesteps": 200}))
        evaluation = _FakeEvalCallback(n_eval_episodes=2)
        robust = RobustBestModelCallback(evaluation, tmp_path)
        seed_resume_eval_state(evaluation, [robust], record)
        assert evaluation.best_mean_reward == 80 and robust.best_score == 70
        robust.model = SimpleNamespace(
            save=lambda stem: Path(f"{stem}.zip").write_bytes(b"improved"),
            get_vec_normalize_env=lambda: SimpleNamespace(save=lambda path: Path(path).write_bytes(b"matching")),
        )
        evaluation.evaluations_results.append(np.array([75, 75]))
        assert robust._on_step()
        assert robust.best_score == 75 and evaluation.best_mean_reward == 80
        assert (tmp_path / "robust_best_model.zip").read_bytes() == b"improved"
        assert (tmp_path / "robust_best_model_vecnorm.pkl").read_bytes() == b"matching"

    @pytest.mark.parametrize("structured", [False, True])
    @pytest.mark.parametrize("problem", [None, "future", "missing", "corrupt", "wrong_stats", "wrong_task", "no_eval"])
    def test_only_matching_pairs_protect_their_own_scores(self, tmp_path, structured, problem):
        from environments.shared.file_io import sha256_file
        from environments.shared.run_layout import StageLayout
        from environments.shared.task_fingerprint import MODEL_TASK_ATTRIBUTE

        def layout(name):
            root = tmp_path / name
            root.mkdir()
            if structured:
                (root / "provenance.json").write_text(json.dumps({"artifact_layout": "stages/v1"}))
                root = root / "stages" / "01_hold"
            stage = StageLayout(root)
            stage.checkpoints.mkdir(parents=True)
            stage.training.mkdir(exist_ok=True)
            return stage

        source, dest = layout("source"), layout("dest")
        models = source.checkpoints

        def pair(name, step, stats, task="hold"):
            with zipfile.ZipFile(models / f"{name}.zip", "w") as archive:
                archive.writestr("data", json.dumps({"num_timesteps": step, MODEL_TASK_ATTRIBUTE: task}))
                archive.writestr("policy.pth", name)
            (models / stats).write_bytes(pickle.dumps(name))
            return dict(
                name=name,
                checkpoint_sha256=sha256_file(models / f"{name}.zip"),
                normalization_sha256=sha256_file(models / stats),
            )

        pair("stage1_200_steps", 200, "stage1_vecnormalize_200_steps.pkl")
        ranked = [
            pair("robust_best_model", 200, "robust_best_model_vecnorm.pkl"),
            pair(
                "best_model",
                {"future": 300, "no_eval": 150}.get(problem, 100),
                "best_model_vecnorm.pkl",
                "walk" if problem == "wrong_task" else "hold",
            ),
            pair("stage1_final", 300, "stage1_final_vecnorm.pkl"),
        ]
        stats = models / "best_model_vecnorm.pkl"
        if problem == "missing":
            stats.unlink()
        elif problem == "corrupt":
            stats.write_bytes(b"truncated")
        else:
            (models / "handoff_choice.json").write_text(json.dumps({"candidates": ranked}))
            if problem == "wrong_stats":
                stats.write_bytes((models / "robust_best_model_vecnorm.pkl").read_bytes())
        _write_prior_npz(source.training / "evaluations.npz", [[0, 200], [80, 80], [999, 999]], [100, 200, 300])
        original = {p.name: p.read_bytes() for p in models.iterdir()}
        evaluation = _FakeEvalCallback(n_eval_episodes=2)
        robust = RobustBestModelCallback(evaluation, dest.checkpoints)
        inherit_resume_bests(
            evaluation,
            [robust],
            checkpoint=models / "stage1_200_steps.zip",
            vecnorm=models / "stage1_vecnormalize_200_steps.pkl",
            destination=dest,
            max_timesteps=200,
        )
        assert evaluation.best_mean_reward == (100 if problem is None else -np.inf)
        assert robust.best_score == 80 and robust._last_seen_n == 2
        assert evaluation.evaluations_timesteps == [100, 200]
        assert {p.name: p.read_bytes() for p in models.iterdir()} == original
        names = ["robust_best_model"] if problem else ["robust_best_model", "best_model"]
        assert {p.name: p.read_bytes() for p in dest.checkpoints.iterdir()} == {
            name + suffix: original[name + suffix] for name in names for suffix in (".zip", "_vecnorm.pkl")
        }
        # Even a reclaim before the first new evaluation retains the evidence.
        again = _FakeEvalCallback(n_eval_episodes=2)
        tracker = RobustBestModelCallback(again, dest.checkpoints)
        assert seed_resume_eval_state(again, [tracker], dest.training / "evaluations.npz") == 2
        assert (again.best_mean_reward, tracker.best_score) == (evaluation.best_mean_reward, robust.best_score)


class TestSeedResumeEvalStateDiagnosticsAlignment:
    """The Phase R diff review's headline regression, pinned.

    StageGatePlateauCallback resolves the hold-gate capture series by the
    ABSOLUTE index into evaluations_results; seeding SB3's lists without
    padding the parallel series (or advancing the eval-count cursors) makes
    every post-resume evaluation's hold panel resolve to None — gate
    telemetry silently stops for the whole resumed session.
    """

    def test_parallel_series_are_padded_and_cursors_advanced(self, tmp_path):
        npz = tmp_path / "evaluations.npz"
        _write_prior_npz(npz, [[10.0, 20.0], [30.0, 40.0], [50.0, 60.0]])
        eval_cb = _FakeStageAwareEvalCallback(n_eval_episodes=2)
        plateau = _FakeCursorCallback()
        seeded = seed_resume_eval_state(eval_cb, [plateau], npz)

        assert seeded == 3
        assert eval_cb.seeded_n == 3
        # Positional alignment: series length == results length, so the next
        # real evaluation appends at the SAME index in both.
        assert len(eval_cb.evaluations_unsupported_duties) == len(eval_cb.evaluations_results)
        # And the cursor starts past the seeded history so it is not
        # reprocessed as new evaluations.
        assert plateau._last_seen_n_evals == 3

    def test_real_stage_aware_callback_pads_all_series(self):
        # The real class must expose the seam the seeding relies on, with
        # every parallel series padded to the same length.
        eval_diag = pytest.importorskip("environments.shared.eval_diagnostics")
        cb = eval_diag.StageAwareEvalCallback.__new__(eval_diag.StageAwareEvalCallback)
        for attr in (
            "evaluations_forward_velocities",
            "evaluations_unsupported_duties",
            "evaluations_bilateral_duties",
            "evaluations_action_dc",
            "evaluations_action_ac_rms",
            "evaluations_action_delta",
            "evaluations_action_jerk",
            "evaluations_reward_terms",
        ):
            setattr(cb, attr, [])
        cb.seed_prior_history(4)
        assert all(
            len(getattr(cb, attr)) == 4
            for attr in (
                "evaluations_forward_velocities",
                "evaluations_unsupported_duties",
                "evaluations_bilateral_duties",
                "evaluations_action_dc",
                "evaluations_action_ac_rms",
                "evaluations_action_delta",
                "evaluations_action_jerk",
                "evaluations_reward_terms",
            )
        )


class TestSeedResumeEvalStateGuards:
    def test_ragged_episode_count_seeds_trackers_only(self, tmp_path):
        # Mixing row lengths would make SB3's next np.savez raise on the
        # ragged array — an unrecoverable resume wedge. Trackers still seed.
        npz = tmp_path / "evaluations.npz"
        _write_prior_npz(npz, [[2300.0, 2300.0, 2300.0]])  # 3 episodes/eval
        eval_cb = _FakeEvalCallback(n_eval_episodes=2)  # this session: 2
        _write_best_pairs(tmp_path)
        robust = RobustBestModelCallback(eval_cb, model_dir=tmp_path)
        seeded = seed_resume_eval_state(eval_cb, [robust], npz)

        assert seeded == 0
        assert eval_cb.evaluations_results == []
        assert eval_cb.best_mean_reward == 2300.0
        assert robust.best_score == 2300.0
        assert robust._last_seen_n == 0

    def test_entries_after_the_resumed_checkpoint_are_dropped(self, tmp_path):
        # A crash (or a fallback to an older checkpoint) can postdate the
        # last evaluation; keeping those entries would republish regressing
        # timesteps. The best trackers still cover the full record.
        npz = tmp_path / "evaluations.npz"
        _write_prior_npz(
            npz,
            [[100.0, 100.0], [900.0, 900.0], [2300.0, 2300.0]],
            timesteps=[512, 1024, 1536],
        )
        eval_cb = _FakeEvalCallback(n_eval_episodes=2)
        _write_best_pairs(tmp_path)
        robust = RobustBestModelCallback(eval_cb, model_dir=tmp_path)
        seeded = seed_resume_eval_state(eval_cb, [robust], npz, max_timesteps=1024)

        assert seeded == 2
        assert eval_cb.evaluations_timesteps == [512, 1024]
        # The dropped 1536-step eval held the run's best: still protected.
        assert eval_cb.best_mean_reward == 2300.0
        assert robust.best_score == 2300.0
        assert robust._last_seen_n == 2


class TestIsResumeContinuation:
    @pytest.mark.parametrize("prior", [0, 5_000_000])
    def test_same_stage_periodic_ppo_is_a_continuation(self, prior):
        from environments.shared.train_base import resume_checkpoint_steps

        assert (
            resume_checkpoint_steps(
                f"/run/models/stage2_{prior}_steps.zip",
                task_load_mode="resume_same_stage",
                stage_lbl="stage2",
                algorithm="ppo",
            )
            == prior
        )

    @pytest.mark.parametrize(
        ("load_path", "mode", "stage_lbl", "algorithm"),
        [
            # Curated checkpoints carry no cumulative step count — and are
            # how warm-starts arrive; they must keep fresh-counter
            # semantics.
            ("/run/models/best_model.zip", "resume_same_stage", "stage2", "ppo"),
            ("/run/models/stage2_final.zip", "resume_same_stage", "stage2", "ppo"),
            # A different stage's periodic checkpoint is not THIS stage's
            # continuation.
            ("/run/models/stage1_5000000_steps.zip", "resume_same_stage", "stage2", "ppo"),
            # Boundary crossing is a new stage.
            ("/run/models/stage2_5000000_steps.zip", "initialize_next_stage", "stage2", "ppo"),
            # SAC: the replay buffer is not persisted; continuing the counter
            # would skip SB3's warmup against a near-empty buffer.
            ("/run/models/stage2_5000000_steps.zip", "resume_same_stage", "stage2", "sac"),
            (None, "resume_same_stage", "stage2", "ppo"),
        ],
    )
    def test_everything_else_keeps_fresh_counter_semantics(self, load_path, mode, stage_lbl, algorithm):
        from environments.shared.train_base import resume_checkpoint_steps

        assert resume_checkpoint_steps(load_path, task_load_mode=mode, stage_lbl=stage_lbl, algorithm=algorithm) is None


class TestContinuedCheckpointNumberingSurvivesRetention:
    def test_resumed_checkpoints_outrank_stale_ones(self, tmp_path):
        """TC1's deletion scenario, inverted by the continued counter.

        Pre-crash retention kept stance_{1.5M..3.5M}. With the counter
        continued (reset_num_timesteps=False) the first post-resume
        checkpoint lands ABOVE the stale maximum, so pruning removes the
        oldest stale step-point — never the fresh one.
        """
        for step in (1_500_000, 2_000_000, 2_500_000, 3_000_000, 3_500_000):
            (tmp_path / f"stance_{step}_steps.zip").touch()
            (tmp_path / f"stance_vecnormalize_{step}_steps.pkl").touch()
        # First post-resume save, cumulative numbering.
        (tmp_path / "stance_3600000_steps.zip").touch()
        (tmp_path / "stance_vecnormalize_3600000_steps.pkl").touch()

        removed = prune_periodic_checkpoints(tmp_path, "stance", max_checkpoints=5)

        removed_names = {p.name for p in removed}
        assert "stance_1500000_steps.zip" in removed_names
        assert (tmp_path / "stance_3600000_steps.zip").exists()
        assert (tmp_path / "stance_vecnormalize_3600000_steps.pkl").exists()


class TestResumeLearnWiring:
    def test_resumed_learn_continues_the_step_counter(self, tmp_path):
        """End-to-end through real SB3: counter, filenames, schedule progress.

        This is the runtime probe from the review, pinned: save at N steps,
        reload, learn more with ``reset_num_timesteps=False`` — the counter
        and the checkpoint filenames must stay cumulative.
        """
        from stable_baselines3 import PPO
        from stable_baselines3.common.callbacks import CheckpointCallback

        TinyEnv = tiny_env_class(obs_dim=2)
        model = PPO("MlpPolicy", TinyEnv(), n_steps=32, batch_size=32, verbose=0)
        model.learn(total_timesteps=64)
        assert model.num_timesteps == 64
        model.save(tmp_path / "ckpt")

        resumed = PPO.load(tmp_path / "ckpt", env=TinyEnv())
        assert resumed.num_timesteps == 64  # restored from the checkpoint

        ckpt_cb = CheckpointCallback(save_freq=32, save_path=str(tmp_path), name_prefix="stage1")
        resumed.learn(total_timesteps=64, callback=ckpt_cb, reset_num_timesteps=False)

        # Counter continued: 64 + 64, not restarted at 0.
        assert resumed.num_timesteps == 128
        # Periodic filenames stay on the cumulative axis (>= 64), so
        # retention's keep-the-largest ordering keeps the FRESH ones.
        steps = sorted(int(p.name.split("_")[1]) for p in tmp_path.glob("stage1_*_steps.zip"))
        assert steps and min(steps) > 64


@pytest.mark.parametrize(
    "load_path, mode, algorithm, expected",
    [
        ("m/stage2_5000000_steps.zip", "resume_same_stage", "ppo", 3_000_000),
        ("m/stage2_12000000_steps", "resume_same_stage", "ppo", 0),
        ("m/stage1_5000000_steps.zip", "resume_same_stage", "ppo", None),
        ("m/stage2_5000000_steps.zip", "resume_same_stage", "sac", None),
        ("m/stage1_5000000_steps.zip", "initialize_next_stage", "ppo", None),
        ("m/best_model.zip", "resume_same_stage", "ppo", None),
        (None, "resume_same_stage", "ppo", None),
    ],
)
def test_default_resume_timesteps(load_path, mode, algorithm, expected):
    assert _default_resume_timesteps(load_path, mode, 8_000_000, stage_lbl="stage2", algorithm=algorithm) == expected


class TestWarmupMarkerClearedOnResume:
    def test_marker_is_cleared_for_resume_same_stage(self):
        """EE3: a mid-warm-up checkpoint must not disable entropy decay forever."""
        from environments.shared.curriculum.schedules import ENT_COEF_WARMUP_MARKER
        from environments.shared.train_base import _create_or_load_model

        class FakeModel:
            pass

        loaded = FakeModel()
        setattr(loaded, ENT_COEF_WARMUP_MARKER, True)

        class FakeAlg:
            @staticmethod
            def load(path, env=None, **kwargs):
                return loaded

        model = _create_or_load_model(
            {"PPO": FakeAlg, "SAC": FakeAlg},
            "ppo",
            {},
            train_env=None,
            load_path="/fake/mid_warmup_ckpt.zip",
            task_load_mode="resume_same_stage",
        )
        assert getattr(model, ENT_COEF_WARMUP_MARKER) is False

    def test_marker_survives_boundary_crossing_load(self):
        """initialize_next_stage attaches a fresh warm-up, which owns the marker."""
        from environments.shared.curriculum.schedules import ENT_COEF_WARMUP_MARKER
        from environments.shared.train_base import _create_or_load_model

        class FakeModel:
            pass

        loaded = FakeModel()
        setattr(loaded, ENT_COEF_WARMUP_MARKER, True)

        class FakeAlg:
            @staticmethod
            def load(path, env=None, **kwargs):
                return loaded

        model = _create_or_load_model(
            {"PPO": FakeAlg, "SAC": FakeAlg},
            "ppo",
            {},
            train_env=None,
            load_path="/fake/mid_warmup_ckpt.zip",
            task_load_mode="initialize_next_stage",
        )
        assert getattr(model, ENT_COEF_WARMUP_MARKER) is True


class TestPublishCheckpointPairCallback:
    def test_publishes_pairs_atomically_and_clears_scratch(self, tmp_path):
        from environments.shared.curriculum.checkpoints import PublishCheckpointPairCallback

        local = tmp_path / "scratch"
        publish = tmp_path / "models"
        local.mkdir()
        publish.mkdir()
        (local / "stage1_100000_steps.zip").write_bytes(b"policy")
        (local / "stage1_vecnormalize_100000_steps.pkl").write_bytes(b"stats")
        (local / "best_model.zip").write_bytes(b"curated")  # not a periodic pair

        cb = PublishCheckpointPairCallback(local_dir=local, publish_dir=publish, name_prefix="stage1", save_freq=10)
        cb._publish()

        assert (publish / "stage1_100000_steps.zip").read_bytes() == b"policy"
        assert (publish / "stage1_vecnormalize_100000_steps.pkl").read_bytes() == b"stats"
        # Published files leave scratch; curated names are not this
        # callback's to move.
        assert not (local / "stage1_100000_steps.zip").exists()
        assert (local / "best_model.zip").exists()
        assert not (publish / "best_model.zip").exists()

    def test_sidecar_publishes_before_model_zip(self, tmp_path, monkeypatch):
        # Each copy is atomic but the pair is not: a reclaim between the two
        # must only ever leave a sidecar-without-zip (invisible to resume),
        # never a zip whose missing sidecar trips the fail-closed guards.
        from environments.shared import file_io
        from environments.shared.curriculum.checkpoints import PublishCheckpointPairCallback

        local = tmp_path / "scratch"
        publish = tmp_path / "models"
        local.mkdir()
        publish.mkdir()
        (local / "stage1_100000_steps.zip").write_bytes(b"policy")
        (local / "stage1_vecnormalize_100000_steps.pkl").write_bytes(b"stats")

        order = []
        real_copy = file_io.atomic_copy
        monkeypatch.setattr(
            file_io, "atomic_copy", lambda src, dst: order.append(Path(src).name) or real_copy(src, dst)
        )
        cb = PublishCheckpointPairCallback(local_dir=local, publish_dir=publish, name_prefix="stage1", save_freq=10)
        cb._publish()
        assert order.index("stage1_vecnormalize_100000_steps.pkl") < order.index("stage1_100000_steps.zip")


class TestRemoteMountDetection:
    def test_drive_and_gcs_paths_are_remote(self):
        from environments.shared.train_base import _is_remote_mount_path

        assert _is_remote_mount_path("/content/drive/MyDrive/run/models")
        assert _is_remote_mount_path("/gcs/bucket/run/models")
        assert not _is_remote_mount_path("/home/user/run/models")


class TestTrainResumeIntegration:
    """Two real train() sessions over the trex hold env.

    Pins the wiring the unit tests cannot see: removing
    ``reset_num_timesteps=not resuming``, the ``seed_resume_eval_state``
    call, or the cumulative checkpoint numbering in ``train()`` passes every
    seam-level test — only driving the real entry point twice catches it
    (Phase R diff review, test-adequacy lens).
    """

    @pytest.mark.parametrize("fresh", [False, True])
    def test_second_session_continues_the_first(self, tmp_path, monkeypatch, fresh):
        pytest.importorskip("mujoco")
        from environments.shared import train_base
        from environments.shared.config import load_all_stages
        from environments.shared.species_registry import get_species_config

        # Smoke budget: skip the 50+30-episode post-training panel and run
        # single-episode evals so the test stays in CI budget.
        monkeypatch.setattr(train_base, "_report_hpt_metrics", lambda *a, **k: None)
        monkeypatch.setattr(train_base, "_eval_episodes_for_stage", lambda cfg: 1)

        out = tmp_path / "run"
        configs = load_all_stages(ModelId("tyrannosaurus_rex", "anatomical"))
        configs[1]["env_kwargs"]["max_episode_steps"] = 260
        configs[1]["ppo_kwargs"].update(n_steps=128, batch_size=64, n_epochs=1)
        # One seed per heading for the end-of-training handoff choice's selection grid (decision D-D80): a
        # diagnostic key, in no gate or recipe digest, which keeps the choice's real path at a CI-sized cost.
        configs[1]["curriculum_kwargs"]["hold_report_episodes"] = 1
        common = dict(
            species_cfg=get_species_config(ModelId("tyrannosaurus_rex", "anatomical")),
            stage_configs=configs,
            stage=1,
            n_envs=1,
            seed=11,
            eval_freq=128,
            save_freq=128,
            verbose=0,
            use_tensorboard=False,
            output_dir=str(out),
        )

        train_base.train(total_timesteps=384, **common)
        models = out / "models"
        session1_steps = sorted(int(p.name.split("_")[1]) for p in models.glob("stage1_*_steps.zip"))
        with np.load(out / "evaluations.npz") as data:
            ev1 = dict(data)
        assert session1_steps, "session 1 wrote no periodic checkpoints"
        # RP4: a from-scratch stage records no load lineage at all.
        from environments.shared.config import LOAD_LINEAGE_KEYS
        from environments.shared.result_bundle import sha256_file

        scratch_run = json.loads((out / "stage_config.json").read_text())["run"]
        assert not set(LOAD_LINEAGE_KEYS) & set(scratch_run)

        newest = models / f"stage1_{session1_steps[-1]}_steps.zip"
        if fresh:
            # Make every new evaluation lose to the original winners, as
            # in a continuation that would otherwise offer only the final.
            prior = dict(ev1)
            prior["results"] += 1e6
            np.savez(out / "evaluations.npz", **prior)
            source = models
            originals = {p.name: p.read_bytes() for p in source.glob("*best_model*")}
            assert len(originals) == 4
            out = tmp_path / "continued"
            common["output_dir"] = str(out)
            models = out / "models"
        train_base.train(total_timesteps=256, load_path=str(newest), **common)
        if fresh:
            assert {p.name: p.read_bytes() for p in source.glob("*best_model*")} == originals
            assert {p.name: p.read_bytes() for p in models.glob("*best_model*")} == originals
            choice = json.loads((models / "handoff_choice.json").read_text())
            assert [c["name"] for c in choice["candidates"]] == ["robust_best_model", "best_model", "stage1_final"]

        # RP4: the resumed stage records the checkpoint it entered on — path
        # as given, mode, the ZIP's hash, and the task digest it carried.
        resumed_run = json.loads((out / "stage_config.json").read_text())["run"]
        assert resumed_run["load_path"] == str(newest)
        assert resumed_run["load_mode"] == "resume_same_stage"
        assert resumed_run["parent_checkpoint_sha256"] == sha256_file(newest)
        current_task = json.loads((out / "task_fingerprint.json").read_text())["task_sha256"]
        assert resumed_run["parent_task_sha256"] == current_task

        session2_steps = sorted(int(p.name.split("_")[1]) for p in models.glob("stage1_*_steps.zip"))
        # TC1: the counter continued — every new checkpoint is numbered past
        # the loaded one, so retention keeps fresh checkpoints.
        assert max(session2_steps) > session1_steps[-1]
        assert min(session2_steps) >= session1_steps[0]
        if fresh:
            assert min(session2_steps) > session1_steps[-1]
        # TC2: the published eval history was appended, not replaced, and
        # stays on one monotonic cumulative axis.
        ev2 = np.load(out / "evaluations.npz")
        assert len(ev2["results"]) > len(ev1["results"])
        timesteps = [int(v) for v in ev2["timesteps"]]
        assert timesteps == sorted(timesteps)
        assert timesteps[: len(ev1["timesteps"])] == [int(v) for v in ev1["timesteps"]]
