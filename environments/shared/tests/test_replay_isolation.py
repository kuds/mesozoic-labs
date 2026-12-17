"""The replays' child process, the media steps' ``media_status.json`` and the repair of a stage's missing media.

Between 2026-12-05 and 2026-12-10 every SB3 notebook run on a Colab runtime
without a GPU stopped after its gate with no figure, replay or bundle: the
figures and replays were published together, and whatever ended the process
during the replays took both.  These tests pin the fix
(``reporting/media_runtime.py``): the figures publish before the replays
start; the replays render in a child process whose crash, error or hang costs
the replays alone (the ones that finished are kept, a cut-short one never),
and which is stopped only when it makes no progress, never for being slow;
each step leaves its start and outcome in ``media_status.json``; and
``regenerate_stage_media`` draws a judged stage's missing media without
judging it again.

The test suite records replays in-process (``conftest.py`` sets
``MESOZOIC_REPLAY_ISOLATION=inline``); the tests here pass the mode
explicitly, and stand in for the real worker
(:data:`~environments.shared.reporting.media_runtime.REPLAY_WORKER_MODULE`)
with one that crashes, fails or hangs on purpose.  The real worker module
runs here in-process with its recorder patched, and as a child with a
recorder that hangs (its guards: its parent's death, its own deadline); over
a real species configuration it needs SB3 (``test_replay_worker_sb3.py``).
"""

from __future__ import annotations

import contextlib
import json
import logging
import math
import os
import signal
import subprocess
import sys
import textwrap
import time
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from environments.shared.model_id import ModelId
from environments.shared.plant_contract import PlantCompatibilityError
from environments.shared.reporting import (
    StageConfigMismatchError,
    media_runtime,
    missing_stage_media,
    regenerate_stage_media,
    stage_layout,
)
from environments.shared.reporting.media_runtime import (
    MEDIA_STATUS_FILENAME,
    MEDIA_STATUS_SCHEMA,
    MediaStatus,
    read_media_status,
    resolve_replay_isolation,
    resolve_replay_settings,
    resolve_replay_timeout,
    run_replay_worker,
    unfinished_media_steps,
)

VELOCIRAPTOR_MONGOLIENSIS = ModelId("velociraptor_mongoliensis", "anatomical")


class StubEnv:
    """An env class the replay child can rebuild by its import path; built here only for the node's control step."""

    dt = 0.02

    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs

    def close(self) -> None:
        pass


def _importable_species() -> Any:
    from types import SimpleNamespace

    return SimpleNamespace(model_id=VELOCIRAPTOR_MONGOLIENSIS, env_class=StubEnv)


#: A stand-in for the replay worker: records the "selected" replay (a video and its stance CSV) and lists it, starts
#: the "final" one, then does what FAKE_REPLAY_WORKER_MODE says.  It speaks the real worker's protocol: the request
#: pickle, progress.json listing each finished replay's files, result.json at the end, LEVEL-prefixed log lines.
FAKE_WORKER = textwrap.dedent(
    """
    import json
    import os
    import pickle
    import subprocess
    import sys
    import time
    from pathlib import Path


    def _write(path, data):
        part = Path(str(path) + ".part")
        part.write_text(json.dumps(data))
        os.replace(part, path)


    def main():
        # As the real worker's guard does: a stack dump on the parent's SIGUSR1 before it kills a hung child.
        import faulthandler
        import signal

        if hasattr(signal, "SIGUSR1"):
            faulthandler.register(signal.SIGUSR1, all_threads=True)
        request = pickle.loads(Path(sys.argv[1]).read_bytes())
        out = Path(request["output_dir"])
        mode = os.environ.get("FAKE_REPLAY_WORKER_MODE", "done")
        seen = os.environ.get("FAKE_REPLAY_WORKER_SEEN")
        if seen:
            keys = (
                "model_id", "env_class", "stage", "algorithm", "seed", "stage_dir", "model_dir",
                "parent_pid", "timeout_s",
            )
            _write(seen, {key: request[key] for key in keys})
        print("INFO fake.worker: recording the selected replay", flush=True)
        (out / "selected.mp4").write_bytes(b"selected")
        (out / "selected_stance.csv").write_text("t\\n0\\n")
        recorded = [{"label": "selected", "files": ["selected.mp4", "selected_stance.csv"]}]
        if mode == "traversal":
            recorded[0]["files"] += ["../escape.mp4", "missing.mp4"]
            (out.parent / "escape.mp4").write_bytes(b"outside")
        _write(request["progress_path"], {"recorded": recorded})
        (out / "final.mp4").write_bytes(b"cut short")
        if mode in ("slow", "stall"):
            # A slow renderer: a heartbeat every BEAT_S, for longer in all than the parent's timeout.
            beat_s = float(os.environ.get("FAKE_REPLAY_WORKER_BEAT_S", "0.25"))
            for beat in range(1, int(os.environ.get("FAKE_REPLAY_WORKER_BEATS", "16")) + 1):
                time.sleep(beat_s)
                _write(request["heartbeat_path"], {"beats": beat})
            if mode == "stall":
                time.sleep(600)
        if mode == "crash":
            os.abort()
        if mode == "hang":
            child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(600)"])
            Path(os.environ["FAKE_REPLAY_WORKER_GRANDCHILD"]).write_text(str(child.pid))
            time.sleep(600)
        if mode == "plant":
            _write(request["result_path"], {"status": "plant_incompatible", "message": "the plant changed"})
            return 0
        if mode == "error":
            print("ERROR fake.worker: the encoder failed", flush=True)
            _write(request["result_path"], {"status": "error", "message": "RuntimeError: the encoder failed"})
            return 1
        recorded.append({"label": "final", "files": ["final.mp4"]})
        _write(request["progress_path"], {"recorded": recorded})
        warnings = 1 if mode in ("warned", "replay_error") else 0
        result = {"status": "done", "message": None, "warnings": warnings, "first_warning": "slow" if warnings else None}
        if mode == "replay_error":
            result["replay_error"] = "RuntimeError: EGL_BAD_ALLOC"
        _write(request["result_path"], result)
        return 0


    sys.exit(main())
    """
)


@pytest.fixture
def fake_worker(tmp_path, monkeypatch):
    """Point the replay child at :data:`FAKE_WORKER`; returns a function that sets its mode."""
    modules = tmp_path / "fake_modules"
    modules.mkdir()
    (modules / "fake_replay_worker.py").write_text(FAKE_WORKER, encoding="utf-8")
    monkeypatch.setenv("PYTHONPATH", str(modules))
    monkeypatch.setattr(media_runtime, "REPLAY_WORKER_MODULE", "fake_replay_worker")
    # The private directory lives here, so a test can see it removed.
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    monkeypatch.setattr("tempfile.tempdir", str(scratch))

    def set_mode(mode: str) -> None:
        monkeypatch.setenv("FAKE_REPLAY_WORKER_MODE", mode)

    set_mode("done")
    return set_mode


def _request(stage_dir: Path) -> dict[str, Any]:
    return {
        "model_id": ("velociraptor_mongoliensis", "anatomical"),
        "env_class": ("environments.velociraptor_mongoliensis.envs.velociraptor_mongoliensis_env", "Env"),
        "stage_config": {"env_kwargs": {}},
        "stage": "hold",
        "algorithm": "ppo",
        "stage_dir": str(stage_dir),
        "model_dir": str(stage_dir / "models"),
        "seed": 42,
    }


def _alive(pid: int) -> bool:
    """Whether *pid* is a process that has not exited (on Linux, a zombie waiting to be reaped has)."""
    if not Path("/proc").is_dir():
        # No /proc (macOS): only whether the pid exists.
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return False
        except PermissionError:
            return True
        return True
    try:
        state = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0]
    except (OSError, IndexError):
        return False
    return state not in ("Z", "X")


class TestModes:
    def test_the_child_is_the_default_and_the_environment_or_the_caller_can_choose(self, monkeypatch):
        monkeypatch.delenv(media_runtime.REPLAY_ISOLATION_ENV, raising=False)
        assert resolve_replay_isolation() == "process"
        monkeypatch.setenv(media_runtime.REPLAY_ISOLATION_ENV, "inline")
        assert resolve_replay_isolation() == "inline"
        assert resolve_replay_isolation("process") == "process"
        with pytest.raises(ValueError, match="replay_isolation must be one of process, inline"):
            resolve_replay_isolation("thread")
        monkeypatch.setenv(media_runtime.REPLAY_ISOLATION_ENV, "fork")
        with pytest.raises(ValueError, match="MESOZOIC_REPLAY_ISOLATION must be one of"):
            resolve_replay_isolation()

    def test_the_timeout_without_progress_defaults_to_ten_minutes_and_must_be_a_finite_positive_week_at_most(
        self, monkeypatch
    ):
        monkeypatch.delenv(media_runtime.REPLAY_TIMEOUT_ENV, raising=False)
        assert resolve_replay_timeout() == 600.0
        monkeypatch.setenv(media_runtime.REPLAY_TIMEOUT_ENV, "90")
        assert resolve_replay_timeout() == 90.0
        assert resolve_replay_timeout(5) == 5.0
        assert resolve_replay_timeout(7 * 86400) == 7 * 86400.0
        for bad in (0, -1.0, math.inf, math.nan, 7 * 86400 + 1, 1e12):
            with pytest.raises(ValueError, match=r"must be more than 0 and at most 604800 s"):
                resolve_replay_timeout(bad)
        monkeypatch.setenv(media_runtime.REPLAY_TIMEOUT_ENV, "inf")
        with pytest.raises(ValueError, match="at most 604800 s"):
            resolve_replay_timeout()
        monkeypatch.setenv(media_runtime.REPLAY_TIMEOUT_ENV, "soon")
        with pytest.raises(ValueError, match="must be a number of seconds"):
            resolve_replay_timeout()

    def test_the_timeout_is_resolved_for_the_child_only(self, monkeypatch):
        monkeypatch.setenv(media_runtime.REPLAY_TIMEOUT_ENV, "30m")
        assert resolve_replay_settings("inline") == ("inline", None)
        with pytest.raises(ValueError, match="must be a number of seconds, not '30m'"):
            resolve_replay_settings("process")
        monkeypatch.setenv(media_runtime.REPLAY_TIMEOUT_ENV, "60")
        assert resolve_replay_settings("process") == ("process", 60.0)


class TestReplayWorker:
    def test_a_finished_child_hands_over_every_replay_and_its_warnings(self, tmp_path, fake_worker, monkeypatch):
        seen = tmp_path / "seen.json"
        monkeypatch.setenv("FAKE_REPLAY_WORKER_SEEN", str(seen))
        out = tmp_path / "replays"
        out.mkdir()
        outcome = run_replay_worker(_request(tmp_path / "stage"), replays_out=out, timeout_s=60)
        assert outcome["status"] == "done" and outcome["returncode"] == 0
        assert outcome["files"] == ["final.mp4", "selected.mp4", "selected_stance.csv"]
        assert sorted(path.name for path in out.iterdir()) == outcome["files"]
        assert "warnings" not in outcome
        request = json.loads(seen.read_text())
        assert request["model_id"] == ["velociraptor_mongoliensis", "anatomical"]
        # What the child guards itself with: its parent, to die with it, and the timeout, to end itself after it.
        assert (request["parent_pid"], request["timeout_s"]) == (os.getpid(), 60.0)
        assert not list((tmp_path / "scratch").iterdir()), "the private request directory is removed"

    def test_a_child_whose_recorder_logged_warnings_finished_but_not_cleanly(self, tmp_path, fake_worker):
        fake_worker("warned")
        out = tmp_path / "replays"
        out.mkdir()
        outcome = run_replay_worker(_request(tmp_path / "stage"), replays_out=out, timeout_s=60)
        assert outcome["status"] == "warned" and outcome["returncode"] == 0
        assert (outcome["warnings"], outcome["first_warning"]) == (1, "slow")
        assert outcome["files"] == ["final.mp4", "selected.mp4", "selected_stance.csv"]

    def test_a_crash_costs_the_replay_it_cut_short_only(self, tmp_path, fake_worker, caplog):
        fake_worker("crash")
        out = tmp_path / "replays"
        out.mkdir()
        with caplog.at_level(logging.WARNING, logger=media_runtime.__name__):
            outcome = run_replay_worker(_request(tmp_path / "stage"), replays_out=out, timeout_s=60)
        assert outcome["status"] == "crashed" and outcome["signal"] == "SIGABRT" and outcome["returncode"] < 0
        assert sorted(path.name for path in out.iterdir()) == ["selected.mp4", "selected_stance.csv"]
        assert "final.mp4" not in outcome["files"], "a replay the crash cut short is never published"
        warning = next(record for record in caplog.records if "did not finish" in record.getMessage())
        assert "crashed" in warning.getMessage() and "recording the selected replay" in warning.getMessage()
        assert not list((tmp_path / "scratch").iterdir())

    def test_a_hang_is_killed_at_the_timeout_with_its_children(self, tmp_path, fake_worker, monkeypatch):
        fake_worker("hang")
        grandchild = tmp_path / "grandchild.pid"
        monkeypatch.setenv("FAKE_REPLAY_WORKER_GRANDCHILD", str(grandchild))
        out = tmp_path / "replays"
        out.mkdir()
        started = time.monotonic()
        outcome = run_replay_worker(_request(tmp_path / "stage"), replays_out=out, timeout_s=3)
        assert time.monotonic() - started < 30
        assert outcome["status"] == "timeout" and outcome["signal"] == "SIGKILL"
        assert outcome["detail"].startswith("no frame rendered and no file written for 3 s, after ")
        assert outcome["detail"].endswith("the worker was taken for hung and killed")
        assert outcome["files"] == ["selected.mp4", "selected_stance.csv"]
        pid = int(grandchild.read_text())
        deadline = time.monotonic() + 10
        while _alive(pid) and time.monotonic() < deadline:
            time.sleep(0.1)
        assert not _alive(pid), "the encoder a hung worker started is killed with it (its process group)"

    @pytest.mark.skipif(not hasattr(signal, "SIGUSR1"), reason="the stack is asked for with SIGUSR1 (POSIX)")
    def test_a_hung_child_is_asked_for_its_stack_before_the_kill(self, tmp_path, fake_worker, caplog, monkeypatch):
        fake_worker("stall")
        monkeypatch.setenv("FAKE_REPLAY_WORKER_BEATS", "1")
        out = tmp_path / "replays"
        out.mkdir()
        with caplog.at_level(logging.WARNING, logger=media_runtime.__name__):
            outcome = run_replay_worker(_request(tmp_path / "stage"), replays_out=out, timeout_s=1.5)
        assert outcome["status"] == "timeout" and outcome["signal"] == "SIGKILL"
        (warning,) = [record.getMessage() for record in caplog.records if "did not finish" in record.getMessage()]
        assert "(most recent call first)" in warning and 'File "' in warning, "where it hung, in the printed log"

    def test_the_printed_log_keeps_a_whole_stack_dump(self):
        lines = [f"INFO worker: line {index}" for index in range(100)]
        dump = ["Thread 0x0001 (most recent call first):"] + [f'  File "m.py", line {i} in f{i}' for i in range(60)]
        dump += ["Current thread 0x0002 (most recent call first):", '  File "w.py", line 1 in main']
        tail = media_runtime._log_tail(lines + dump)
        assert tail[-len(dump) :] == dump and len(tail) >= len(dump), "the whole dump, from its first thread"
        assert media_runtime._log_tail(lines) == lines[-media_runtime._LOG_TAIL_LINES :]

    def test_a_slow_child_that_keeps_rendering_is_never_stopped(self, tmp_path, fake_worker):
        """Software rendering of a heavy model takes hours: only a child without progress is taken for hung."""
        fake_worker("slow")
        out = tmp_path / "replays"
        out.mkdir()
        outcome = run_replay_worker(_request(tmp_path / "stage"), replays_out=out, timeout_s=1.5)
        assert outcome["status"] == "done", outcome
        assert outcome["elapsed_s"] > 1.5 * 2, "it ran well past the timeout, beating all the while"
        assert outcome["files"] == ["final.mp4", "selected.mp4", "selected_stance.csv"]

    def test_a_child_that_stops_beating_is_killed_a_timeout_after_its_last_beat(self, tmp_path, fake_worker):
        fake_worker("stall")
        out = tmp_path / "replays"
        out.mkdir()
        outcome = run_replay_worker(_request(tmp_path / "stage"), replays_out=out, timeout_s=1.5)
        assert outcome["status"] == "timeout" and outcome["signal"] == "SIGKILL"
        # Sixteen beats a quarter second apart, then nothing: killed about 1.5 s after the last one, not at 1.5 s.
        assert outcome["elapsed_s"] >= 4.0 + 1.5 - 0.5, outcome
        assert outcome["files"] == ["selected.mp4", "selected_stance.csv"]

    def test_a_replay_that_raised_is_a_failed_step_to_record_again(self, tmp_path, fake_worker):
        fake_worker("replay_error")
        out = tmp_path / "replays"
        out.mkdir()
        outcome = run_replay_worker(_request(tmp_path / "stage"), replays_out=out, timeout_s=60)
        assert outcome["status"] == "failed" and outcome["returncode"] == 0
        assert outcome["detail"] == "a replay raised RuntimeError: EGL_BAD_ALLOC"
        assert outcome["files"] == ["final.mp4", "selected.mp4", "selected_stance.csv"]

    def test_an_interrupt_kills_the_child_and_its_children(self, tmp_path, fake_worker, monkeypatch):
        """Ctrl-C (or Colab's stop button) reaches the notebook's process only; the child, in a session of its own,
        and the encoder it started are killed with it, and nothing it recorded is published."""
        import subprocess as subprocess_module

        fake_worker("hang")
        grandchild = tmp_path / "grandchild.pid"
        monkeypatch.setenv("FAKE_REPLAY_WORKER_GRANDCHILD", str(grandchild))
        real_wait = subprocess_module.Popen.wait

        def interrupted(self, timeout=None):
            if timeout is not None:
                deadline = time.monotonic() + 30
                while not grandchild.exists() and time.monotonic() < deadline:
                    time.sleep(0.1)
                raise KeyboardInterrupt
            return real_wait(self, timeout=timeout)

        monkeypatch.setattr(subprocess_module.Popen, "wait", interrupted)
        out = tmp_path / "replays"
        out.mkdir()
        with pytest.raises(KeyboardInterrupt):
            run_replay_worker(_request(tmp_path / "stage"), replays_out=out, timeout_s=600)
        pid = int(grandchild.read_text())
        deadline = time.monotonic() + 10
        while _alive(pid) and time.monotonic() < deadline:
            time.sleep(0.1)
        assert not _alive(pid)
        assert not list(out.iterdir()) and not list((tmp_path / "scratch").iterdir())

    def test_a_plant_mismatch_is_raised_after_the_finished_replays_are_kept(self, tmp_path, fake_worker):
        fake_worker("plant")
        out = tmp_path / "replays"
        out.mkdir()
        with pytest.raises(PlantCompatibilityError, match="the plant changed"):
            run_replay_worker(_request(tmp_path / "stage"), replays_out=out, timeout_s=60)
        assert sorted(path.name for path in out.iterdir()) == ["selected.mp4", "selected_stance.csv"]

    def test_an_error_is_an_outcome_with_the_childs_log_at_its_own_level(self, tmp_path, fake_worker, caplog):
        fake_worker("error")
        out = tmp_path / "replays"
        out.mkdir()
        with caplog.at_level(logging.DEBUG, logger=media_runtime.__name__):
            outcome = run_replay_worker(_request(tmp_path / "stage"), replays_out=out, timeout_s=60)
        assert outcome["status"] == "failed" and outcome["returncode"] == 1
        assert outcome["detail"] == "RuntimeError: the encoder failed"
        assert outcome["files"] == ["selected.mp4", "selected_stance.csv"]
        levels = {record.getMessage(): record.levelno for record in caplog.records}
        assert levels["[replay worker] ERROR fake.worker: the encoder failed"] == logging.ERROR
        # A failed child's progress lines are demoted to debug: the warning repeats them once.
        assert levels["[replay worker] INFO fake.worker: recording the selected replay"] == logging.DEBUG

    def test_only_plain_names_the_child_listed_are_copied(self, tmp_path, fake_worker):
        fake_worker("traversal")
        out = tmp_path / "replays"
        out.mkdir()
        outcome = run_replay_worker(_request(tmp_path / "stage"), replays_out=out, timeout_s=60)
        assert outcome["files"] == ["final.mp4", "selected.mp4", "selected_stance.csv"]
        assert not (tmp_path / "escape.mp4").exists() and not (out / "escape.mp4").exists()


class TestMediaStatus:
    def test_deleted_outputs_and_interrupted_attempts_require_repair(self, tmp_path):
        stage = tmp_path / "01_hold"
        stage.mkdir()
        (tmp_path / "provenance.json").write_text('{"report_layout": "run/v1"}')
        status = MediaStatus(stage)
        figures = stage_layout.figures_dir(stage, create=True)
        replays = stage_layout.replays_dir(stage, create=True)
        (figures / "curve.png").write_bytes(b"png")
        (replays / "selected.mp4").write_bytes(b"video")
        status.finish("figures", {}, "done", files=["figures/curve.png", "figures/history.png"])
        status.finish("replays", {}, "done", files=["selected.mp4", "final.mp4"])
        assert media_runtime.media_coverage(stage) == {"figures": "partial", "replays": "partial"}
        status.start("replays")
        (figures / "history.png").write_bytes(b"png")
        assert media_runtime.media_coverage(stage) == {"figures": "done", "replays": "started"}
        assert missing_stage_media(stage) == ("replays",)

    def test_each_step_records_its_start_host_and_outcome(self, tmp_path):
        status = MediaStatus(tmp_path)
        entry = status.start("replays", mode="process", timeout_s=60.0)
        record = json.loads((tmp_path / MEDIA_STATUS_FILENAME).read_text())
        assert record["schema"] == MEDIA_STATUS_SCHEMA
        started = record["steps"]["replays"]
        assert started["status"] == "started" and started["mode"] == "process" and started["timeout_s"] == 60.0
        for key in ("mujoco_gl", "pyopengl_platform", "gpu_visible", "cpu_count", "usable_cpus", "platform"):
            assert key in started["host"], key
        assert unfinished_media_steps(read_media_status(tmp_path)) == [
            f"the replays step started at {started['started_at']} and recorded no outcome: the process ended during "
            "it (or it is still running)"
        ]
        status.finish("replays", entry, "crashed", detail="the worker died of SIGKILL", files=["a.mp4"])
        status.start("figures")
        record = read_media_status(tmp_path)
        assert record is not None
        finished = record["steps"]["replays"]
        assert finished["status"] == "crashed" and finished["started_at"] == started["started_at"]
        assert finished["finished_at"] and finished["files"] == ["a.mp4"]
        assert "process_memory_at_finish" in finished
        assert record["steps"]["figures"]["status"] == "started"

    def test_unfinished_steps_read_back_each_outcome(self):
        record = {
            "schema": MEDIA_STATUS_SCHEMA,
            "steps": {
                "figures": {"status": "failed", "failed": ["gate_progress", "training_history"]},
                "replays": {"status": "timeout", "detail": "no frame rendered and no file written for 600 s"},
            },
        }
        assert unfinished_media_steps(record) == [
            "the figures step ended failed: gate_progress, training_history",
            "the replays step ended timeout: no frame rendered and no file written for 600 s",
        ]
        record["steps"] = {"figures": {"status": "done"}, "replays": {"status": "done"}}
        assert unfinished_media_steps(record) == []
        assert unfinished_media_steps(None) == []

    def test_another_record_is_not_read_and_is_replaced(self, tmp_path):
        (tmp_path / MEDIA_STATUS_FILENAME).write_text(json.dumps({"schema": "other/v1", "steps": {}}))
        assert read_media_status(tmp_path) is None
        MediaStatus(tmp_path).start("figures")
        record = read_media_status(tmp_path)
        assert record is not None and list(record["steps"]) == ["figures"]

    def test_a_record_that_cannot_be_written_never_stops_the_step(self, tmp_path, caplog):
        blocked = tmp_path / "not_a_directory"
        blocked.write_text("")
        status = MediaStatus(blocked)
        with caplog.at_level(logging.WARNING, logger=media_runtime.__name__):
            entry = status.start("figures")
            status.finish("figures", entry, "done")
        assert sum("Could not write" in record.getMessage() for record in caplog.records) == 2


def _stage_inputs(stage_dir: Path) -> None:
    """A judged-to-be stage: fake checkpoints and the two ledgers the figures read."""
    import numpy as np

    model_dir = stage_dir / "models"
    model_dir.mkdir(parents=True)
    for name in ("best_model.zip", "best_model_vecnorm.pkl", "stage1_final.zip", "stage1_final_vecnorm.pkl"):
        (model_dir / name).write_bytes(b"fake")
    np.savez(
        stage_dir / "evaluations.npz",
        results=np.array([[10.0, 12.0], [20.0, 22.0]]),
        ep_lengths=np.array([[100, 110], [200, 210]]),
        timesteps=np.array([50000, 100000]),
    )
    np.savez(
        stage_dir / "gate_progress.npz",
        timesteps=np.array([50000, 100000]),
        mean_reward=np.array([11.0, 21.0]),
        full_horizon_fraction=np.array([0.0, 0.0]),
    )


STAGE_CONFIG = {"name": "Balance", "description": "Stand up", "env_kwargs": {"sim_dt": 0.01}, "ppo_kwargs": {}}


@contextlib.contextmanager
def _inline_recorder(model_id: ModelId, record_stage_video: Any = None):
    """The in-process recorder's SB3 and video steps patched out (the fake checkpoints load as a mock policy)."""
    from environments.shared.plant_contract import attach_plant_identity, current_plant_identity

    fake_model = MagicMock()
    attach_plant_identity(fake_model, current_plant_identity(model_id, verify_generated=False))
    algorithm = MagicMock()
    algorithm.load.return_value = fake_model
    with (
        patch("environments.shared.policy_loading._ensure_sb3", return_value={"PPO": algorithm, "SAC": algorithm}),
        patch("environments.shared.evaluation.record_stage_video", record_stage_video or MagicMock()) as recorder,
    ):
        yield recorder


def _judge(stage_dir: Path, species_cfg: Any, **kwargs: Any) -> dict[str, Any]:
    from environments.shared.reporting import generate_stage_artifacts

    return generate_stage_artifacts(
        species_cfg=species_cfg,
        stage_config=STAGE_CONFIG,
        stage=1,
        algorithm="ppo",
        stage_dir=stage_dir,
        seed=42,
        timesteps=100_000,
        **kwargs,
    )


def _mock_species() -> Any:
    species_cfg = MagicMock()
    species_cfg.model_id = VELOCIRAPTOR_MONGOLIENSIS
    species_cfg.env_class = MagicMock
    return species_cfg


def _figures(stage_dir: Path) -> list[str]:
    figures = stage_layout.figures_dir(stage_dir)
    return sorted(path.name for path in figures.glob("*.png")) if figures.is_dir() else []


class TestGenerateStageArtifacts:
    def test_the_figures_are_published_before_the_first_replay_records(self, tmp_path):
        stage_dir = tmp_path / "01_hold"
        _stage_inputs(stage_dir)
        seen: list[list[str]] = []

        def record_stage_video(*args: Any, **kwargs: Any) -> None:
            seen.append(_figures(stage_dir))

        with _inline_recorder(VELOCIRAPTOR_MONGOLIENSIS, MagicMock(side_effect=record_stage_video)):
            _judge(stage_dir, _mock_species(), replay_isolation="inline")
        assert len(seen) == 2 and seen[0], "the figures are on the stage directory when the replays start"
        assert "training_curves.png" in seen[0] and "gate_progress.png" in seen[0]
        record = read_media_status(stage_dir)
        assert record is not None
        assert record["steps"]["figures"]["status"] == "done" and record["steps"]["replays"]["status"] == "done"
        assert record["steps"]["replays"]["mode"] == "inline"

    def test_a_crashed_replay_child_costs_the_replays_only(self, tmp_path, fake_worker, capsys, monkeypatch):
        from environments.shared.result_bundle import read_gate_verdict

        monkeypatch.delenv(media_runtime.REPLAY_TIMEOUT_ENV, raising=False)
        fake_worker("crash")
        stage_dir = tmp_path / "01_hold"
        _stage_inputs(stage_dir)
        results = _judge(stage_dir, _importable_species(), replay_isolation="process")
        printed = capsys.readouterr().out
        assert (
            "Recording stage 1's replays in a child process (stopped only if it renders nothing for 600 s): MUJOCO_GL="
            in printed
        )
        assert "Stage 1's replays did not finish (crashed: the worker died of SIGABRT" in printed
        assert read_gate_verdict(stage_dir) is not None and "gate_passed" in results
        assert "training_curves.png" in _figures(stage_dir)
        replays = stage_layout.replays_dir(stage_dir)
        assert sorted(path.name for path in replays.iterdir()) == ["selected.mp4", "selected_stance.csv"]
        record = read_media_status(stage_dir)
        assert record is not None
        replay_step = record["steps"]["replays"]
        assert replay_step["status"] == "crashed" and replay_step["signal"] == "SIGABRT"
        assert replay_step["mode"] == "process" and replay_step["timeout_s"] == 600.0
        assert record["steps"]["figures"]["status"] == "done"
        assert not [path.name for path in stage_dir.iterdir() if path.name.startswith(".")], "no temporaries left"

    def test_the_child_gets_the_stage_and_an_importable_env_class(self, tmp_path, fake_worker, monkeypatch):
        seen = tmp_path / "seen.json"
        monkeypatch.setenv("FAKE_REPLAY_WORKER_SEEN", str(seen))
        stage_dir = tmp_path / "01_hold"
        _stage_inputs(stage_dir)
        _judge(stage_dir, _importable_species(), replay_isolation="process", generate_graphs=False)
        request = json.loads(seen.read_text())
        assert request["env_class"] == [__name__, "StubEnv"]
        assert request["model_id"] == ["velociraptor_mongoliensis", "anatomical"]
        assert (request["stage"], request["algorithm"], request["seed"]) == (1, "ppo", 42)
        assert request["model_dir"] == str(stage_dir / "models")
        assert sorted(path.name for path in stage_layout.replays_dir(stage_dir).iterdir()) == [
            "final.mp4",
            "selected.mp4",
            "selected_stance.csv",
        ]
        assert not stage_layout.figures_dir(stage_dir).exists()

    def test_a_configuration_no_child_can_rebuild_records_in_process_and_says_so(self, tmp_path, caplog):
        from types import SimpleNamespace

        class LocalEnv(StubEnv):
            """Defined in a function: no import path leads back to it."""

        stage_dir = tmp_path / "01_hold"
        _stage_inputs(stage_dir)
        species_cfg = SimpleNamespace(model_id=VELOCIRAPTOR_MONGOLIENSIS, env_class=LocalEnv)
        with (
            _inline_recorder(VELOCIRAPTOR_MONGOLIENSIS) as recorder,
            caplog.at_level(logging.WARNING, logger="environments.shared.reporting.stage_artifacts"),
        ):
            _judge(stage_dir, species_cfg, replay_isolation="process", generate_graphs=False)
        assert recorder.call_count == 2
        assert any("cannot be handed to a child process" in record.getMessage() for record in caplog.records)
        record = read_media_status(stage_dir)
        assert record is not None and record["steps"]["replays"]["mode"] == "inline"
        assert "timeout_s" not in record["steps"]["replays"]

    def test_a_replay_that_raised_is_a_failed_step_to_record_again(self, tmp_path, capsys):
        stage_dir = tmp_path / "01_hold"
        _stage_inputs(stage_dir)
        with _inline_recorder(VELOCIRAPTOR_MONGOLIENSIS, MagicMock(side_effect=RuntimeError("EGL: no display"))):
            _judge(stage_dir, _mock_species(), replay_isolation="inline", generate_graphs=False)
        record = read_media_status(stage_dir)
        assert record is not None
        replay_step = record["steps"]["replays"]
        assert (
            replay_step["status"] == "failed"
            and replay_step["detail"] == "a replay raised RuntimeError: EGL: no display"
        )
        assert replay_step["first_warning"] == "Video recording failed. RuntimeError: EGL: no display"
        assert unfinished_media_steps(record) == [
            "the replays step ended failed: a replay raised RuntimeError: EGL: no display"
        ]
        assert "replays" in missing_stage_media(stage_dir), "the repair cell records them again"
        assert "Stage 1's replays did not finish (failed: a replay raised RuntimeError" in capsys.readouterr().out

    def test_a_pair_skipped_for_want_of_its_statistics_is_a_warned_step_not_redrawn(self, tmp_path, capsys):
        stage_dir = tmp_path / "01_hold"
        _stage_inputs(stage_dir)
        (stage_dir / "models" / "best_model_vecnorm.pkl").unlink()

        def recorder(model: Any, *, output_dir: Any, label: str, **kwargs: Any) -> None:
            (Path(output_dir) / f"x_{label}.mp4").write_bytes(b"video")

        with _inline_recorder(VELOCIRAPTOR_MONGOLIENSIS, MagicMock(side_effect=recorder)):
            _judge(stage_dir, _mock_species(), replay_isolation="inline", generate_graphs=False)
        record = read_media_status(stage_dir)
        assert record is not None
        replay_step = record["steps"]["replays"]
        assert replay_step["status"] == "warned" and replay_step["files"] == ["x_final.mp4"]
        assert "selected-checkpoint replay skipped" in replay_step["first_warning"]
        assert "replays" not in missing_stage_media(stage_dir), "recording again would skip the pair again"
        assert "Stage 1's replays finished with 1 warning(s)" in capsys.readouterr().out

    @pytest.mark.parametrize(
        ("variable", "value", "message"),
        [
            (media_runtime.REPLAY_ISOLATION_ENV, "fork", "MESOZOIC_REPLAY_ISOLATION must be one of"),
            (media_runtime.REPLAY_TIMEOUT_ENV, "30m", "must be a number of seconds, not '30m'"),
            (media_runtime.REPLAY_TIMEOUT_ENV, "inf", "at most 604800 s"),
        ],
        ids=["mode", "timeout", "infinite"],
    )
    def test_a_mistyped_replay_setting_is_refused_before_anything_is_judged(
        self, tmp_path, monkeypatch, variable, value, message
    ):
        monkeypatch.setenv(media_runtime.REPLAY_ISOLATION_ENV, "process")
        monkeypatch.setenv(variable, value)
        stage_dir = tmp_path / "01_hold"
        _stage_inputs(stage_dir)
        before = sorted(path.relative_to(stage_dir).as_posix() for path in stage_dir.rglob("*"))
        with pytest.raises(ValueError, match=message):
            _judge(stage_dir, _importable_species())
        assert sorted(path.relative_to(stage_dir).as_posix() for path in stage_dir.rglob("*")) == before

    def test_a_child_that_cannot_start_costs_the_replays_only(self, tmp_path, monkeypatch, capsys, caplog):
        from environments.shared.result_bundle import read_gate_verdict

        monkeypatch.setattr(sys, "executable", str(tmp_path / "no-such-python"))
        stage_dir = tmp_path / "01_hold"
        _stage_inputs(stage_dir)
        with caplog.at_level(logging.WARNING, logger="environments.shared.reporting.stage_artifacts"):
            results = _judge(stage_dir, _importable_species(), replay_isolation="process")
        assert read_gate_verdict(stage_dir) is not None and "gate_passed" in results
        assert "training_curves.png" in _figures(stage_dir)
        record = read_media_status(stage_dir)
        assert record is not None
        replay_step = record["steps"]["replays"]
        assert replay_step["status"] == "failed" and replay_step["detail"].startswith("FileNotFoundError: ")
        assert "Stage 1's replays did not finish (failed: FileNotFoundError" in capsys.readouterr().out
        assert any("failed in this process" in record.getMessage() for record in caplog.records)

    def test_an_env_class_defined_in_main_records_in_process(self, tmp_path, monkeypatch, caplog):
        from types import SimpleNamespace

        main_env = type("MainEnv", (StubEnv,), {"__module__": "__main__"})
        monkeypatch.setattr(sys.modules["__main__"], "MainEnv", main_env, raising=False)
        stage_dir = tmp_path / "01_hold"
        _stage_inputs(stage_dir)
        species_cfg = SimpleNamespace(model_id=VELOCIRAPTOR_MONGOLIENSIS, env_class=main_env)
        with (
            _inline_recorder(VELOCIRAPTOR_MONGOLIENSIS) as recorder,
            caplog.at_level(logging.WARNING, logger="environments.shared.reporting.stage_artifacts"),
        ):
            _judge(stage_dir, species_cfg, replay_isolation="process", generate_graphs=False)
        assert recorder.call_count == 2
        (warning,) = [record for record in caplog.records if "cannot be handed" in record.getMessage()]
        assert warning.exc_info is not None and "defined in __main__" in str(warning.exc_info[1])
        record = read_media_status(stage_dir)
        assert record is not None and record["steps"]["replays"]["mode"] == "inline"

    def test_a_stage_configuration_that_refers_to_main_is_not_handed_to_a_child(self, tmp_path, monkeypatch):
        from environments.shared.reporting.stage_artifacts import _replay_worker_request

        thing = type("MainThing", (), {"__module__": "__main__"})
        monkeypatch.setattr(sys.modules["__main__"], "MainThing", thing, raising=False)
        arguments = {
            "species_cfg": _importable_species(),
            "stage": 1,
            "algorithm": "ppo",
            "stage_dir": tmp_path,
            "model_dir": tmp_path / "models",
            "seed": 42,
        }
        assert _replay_worker_request(stage_config={"env_kwargs": {"sim_dt": 0.01}}, **arguments) is not None
        assert _replay_worker_request(stage_config={"env_kwargs": {"spawn": thing()}}, **arguments) is None

    def test_a_rejudge_removes_the_earlier_judgements_replays(self, tmp_path):
        stage_dir = tmp_path / "01_hold"
        _stage_inputs(stage_dir)
        old = stage_layout.replays_dir(stage_dir, create=True)
        (old / "x_selected.mp4").write_bytes(b"the earlier pair")
        (old / "x_selected_stance.csv").write_text("t\n")
        (stage_dir / "x_final.mp4").write_bytes(b"a legacy root replay")
        with _inline_recorder(VELOCIRAPTOR_MONGOLIENSIS, MagicMock(side_effect=RuntimeError("EGL: no display"))):
            _judge(stage_dir, _mock_species(), replay_isolation="inline", generate_graphs=False)
        assert list(stage_layout.iter_replay_files(stage_dir)) == []
        assert (stage_dir / "x_final.mp4").read_bytes() == b"a legacy root replay"
        assert missing_stage_media(stage_dir) == ("figures", "replays")


class TestWorkerModule:
    """The real :mod:`~environments.shared.reporting.replay_worker`, in this process with its recorder patched."""

    @pytest.fixture(autouse=True)
    def _root_logging(self):
        # main() configures the root logger for a child process of its own (basicConfig(force=True)); put it back.
        root = logging.getLogger()
        handlers, level = root.handlers[:], root.level
        yield
        root.handlers[:] = handlers
        root.setLevel(level)

    def _run(self, tmp_path: Path, monkeypatch, recorder: Any) -> tuple[int, dict[str, Any], dict[str, Any]]:
        import pickle

        from environments.shared.reporting import replay_worker, stage_artifacts

        out = tmp_path / "out"
        out.mkdir()
        request = _request(tmp_path / "stage")
        request.update(
            env_class=(__name__, "StubEnv"),
            output_dir=str(out),
            result_path=str(tmp_path / "result.json"),
            progress_path=str(tmp_path / "progress.json"),
            heartbeat_path=str(tmp_path / "heartbeat.json"),
        )
        (tmp_path / "request.pkl").write_bytes(pickle.dumps(request))
        monkeypatch.setattr(stage_artifacts, "_record_stage_replays", recorder)
        code = replay_worker.main([str(tmp_path / "request.pkl")])
        progress = json.loads((tmp_path / "progress.json").read_text()) if (tmp_path / "progress.json").exists() else {}
        return code, progress, json.loads((tmp_path / "result.json").read_text())

    def test_each_finished_replay_is_listed_and_one_cut_short_never_is(self, tmp_path, monkeypatch):
        def recorder(*, replays_out: Path, on_recorded: Any, species_cfg: Any, **kwargs: Any) -> None:
            assert species_cfg.env_class is StubEnv and species_cfg.model_id == VELOCIRAPTOR_MONGOLIENSIS
            for name in ("x_selected.mp4", "x_selected_front.mp4", "x_selected_stance.csv"):
                (replays_out / name).write_bytes(b"selected")
            on_recorded("selected")
            (replays_out / "x_final.mp4").write_bytes(b"cut short")
            raise RuntimeError("boom")

        code, progress, result = self._run(tmp_path, monkeypatch, recorder)
        assert code == 1
        assert progress == {
            "recorded": [
                {"label": "selected", "files": ["x_selected.mp4", "x_selected_front.mp4", "x_selected_stance.csv"]}
            ]
        }
        assert result["status"] == "error" and result["message"] == "RuntimeError: boom"

    def test_a_finished_recorder_reports_done_with_its_warnings(self, tmp_path, monkeypatch):
        def recorder(*, replays_out: Path, on_recorded: Any, **kwargs: Any) -> None:
            (replays_out / "x_selected.mp4").write_bytes(b"selected")
            on_recorded("selected")
            logging.getLogger("environments.shared.reporting.stage_artifacts").warning("final replay skipped")
            on_recorded("final")

        code, progress, result = self._run(tmp_path, monkeypatch, recorder)
        assert code == 0
        assert progress["recorded"] == [
            {"label": "selected", "files": ["x_selected.mp4"]},
            {"label": "final", "files": []},
        ]
        assert (result["status"], result["warnings"], result["first_warning"]) == ("done", 1, "final replay skipped")

    def test_progress_beats_the_heartbeat_and_a_replay_that_raised_is_reported(self, tmp_path, monkeypatch):
        def recorder(*, replays_out: Path, on_recorded: Any, on_progress: Any, on_failed: Any, **kwargs: Any) -> None:
            for _ in range(5):
                on_progress()
            (replays_out / "x_selected.mp4").write_bytes(b"selected")
            on_recorded("selected")
            logging.getLogger("environments.shared.reporting.stage_artifacts").warning("Video recording failed.")
            on_failed("RuntimeError: EGL_BAD_ALLOC")

        code, progress, result = self._run(tmp_path, monkeypatch, recorder)
        assert code == 0 and progress["recorded"] == [{"label": "selected", "files": ["x_selected.mp4"]}]
        assert (result["status"], result["replay_error"]) == ("done", "RuntimeError: EGL_BAD_ALLOC")
        # The first beat is written at once, and each finished replay writes one however recent the last.
        assert json.loads((tmp_path / "heartbeat.json").read_text()) == {"beats": 6}

    def test_a_plant_mismatch_is_reported_for_the_parent_to_raise(self, tmp_path, monkeypatch):
        def recorder(**kwargs: Any) -> None:
            raise PlantCompatibilityError("the plant changed")

        code, _, result = self._run(tmp_path, monkeypatch, recorder)
        assert code == 0 and result["status"] == "plant_incompatible" and result["message"] == "the plant changed"

    def test_it_needs_exactly_one_request(self, capsys):
        from environments.shared.reporting import replay_worker

        assert replay_worker.main([]) == 2
        assert "usage:" in capsys.readouterr().err


#: A replay worker whose recorder hangs: the real module, run as a child (``python -m``), to test its guards.
HANGING_WORKER = textwrap.dedent(
    """
    import os
    import sys
    import time

    from environments.shared.reporting import replay_worker, stage_artifacts


    def _hang(**kwargs):
        pid_file = os.environ.get("HANGING_WORKER_PID")
        if pid_file:
            with open(pid_file + ".part", "w") as handle:
                handle.write(str(os.getpid()))
            os.replace(pid_file + ".part", pid_file)
        time.sleep(600)


    stage_artifacts._record_stage_replays = _hang
    replay_worker._SELF_DEADLINE_MARGIN_S = float(os.environ.get("HANGING_WORKER_MARGIN", "60"))

    if __name__ == "__main__":
        code = replay_worker.main()
        sys.stdout.flush()
        os._exit(code)
    """
)


class TestWorkerGuards:
    """The real worker's guards, in real children: it never outlives its parent, and never hangs past its timeout."""

    @pytest.fixture
    def hanging(self, tmp_path, monkeypatch) -> dict[str, Any]:
        from environments.shared.paths import REPOSITORY_ROOT

        modules = tmp_path / "hanging_modules"
        modules.mkdir()
        (modules / "hanging_replay_worker.py").write_text(HANGING_WORKER, encoding="utf-8")
        env = dict(os.environ)
        env["PYTHONPATH"] = os.pathsep.join([str(REPOSITORY_ROOT), str(modules)])
        env["HANGING_WORKER_PID"] = str(tmp_path / "worker.pid")
        scratch = tmp_path / "scratch"
        scratch.mkdir()
        env["TMPDIR"] = str(scratch)
        return {"env": env, "pid_file": tmp_path / "worker.pid", "scratch": scratch}

    def _request_file(self, tmp_path: Path, **extra: Any) -> Path:
        import pickle

        out = tmp_path / "out"
        out.mkdir(exist_ok=True)
        request = _request(tmp_path / "stage")
        request.update(
            env_class=("environments.shared.reporting.media_runtime", "MediaStatus"),
            output_dir=str(out),
            result_path=str(tmp_path / "result.json"),
            progress_path=str(tmp_path / "progress.json"),
            **extra,
        )
        path = tmp_path / "request.pkl"
        path.write_bytes(pickle.dumps(request))
        return path

    @pytest.mark.skipif(not sys.platform.startswith("linux"), reason="checked where the parent-death signal is asked")
    def test_a_worker_its_parent_did_not_start_ends_at_once(self, tmp_path, hanging):
        # The parent died before the worker asked to die with it: it is no longer the worker's parent.  (Off Linux a
        # launcher can stand between them, a Windows venv's python.exe, so the check is Linux's alone.)
        request = self._request_file(tmp_path, parent_pid=os.getpid() + 4_000_000, timeout_s=600.0)
        started = time.monotonic()
        child = subprocess.run(
            [sys.executable, "-m", "hanging_replay_worker", str(request)],
            env=hanging["env"],
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        assert child.returncode == 1 and time.monotonic() - started < 120
        assert f"(pid {os.getpid() + 4_000_000}) is gone; exiting" in child.stderr, "it says why, for the parent's log"
        assert not hanging["pid_file"].exists(), "it recorded nothing"
        assert not (tmp_path / "result.json").exists()

    def test_a_worker_nobody_kills_ends_itself_after_its_timeout(self, tmp_path, hanging):
        hanging["env"]["HANGING_WORKER_MARGIN"] = "0.5"
        request = self._request_file(tmp_path, parent_pid=os.getpid(), timeout_s=1.0)
        child = subprocess.run(
            [sys.executable, "-m", "hanging_replay_worker", str(request)],
            env=hanging["env"],
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        assert child.returncode == 1, child.stdout + child.stderr
        assert hanging["pid_file"].exists(), "it had started recording"
        # faulthandler's dump of where it hung, into the log the parent keeps.
        assert "Timeout (0:00:01.500000)!" in child.stderr and "_hang" in child.stderr

    @pytest.mark.skipif(not hasattr(signal, "SIGUSR1"), reason="the stack is asked for with SIGUSR1 (POSIX)")
    def test_a_worker_taken_for_hung_writes_where_it_hung_before_the_kill(self, tmp_path, hanging):
        request = self._request_file(tmp_path, parent_pid=os.getpid(), timeout_s=600.0)
        log_path = tmp_path / "worker.log"
        with (
            log_path.open("w") as log,
            subprocess.Popen(
                [sys.executable, "-m", "hanging_replay_worker", str(request)],
                env=hanging["env"],
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            ) as child,
        ):
            try:
                deadline = time.monotonic() + 120
                while not hanging["pid_file"].exists() and time.monotonic() < deadline:
                    assert child.poll() is None, log_path.read_text()
                    time.sleep(0.1)
                media_runtime._dump_worker_stack(child, posix=True)
                assert child.poll() is None, "asked for its stack, it lives on until the kill"
            finally:
                media_runtime._kill_worker(child, posix=True)
                child.wait()
        text = log_path.read_text()
        assert "(most recent call first)" in text and "in _hang" in text, text

    @pytest.mark.skipif(not sys.platform.startswith("linux"), reason="the parent-death signal is Linux's prctl")
    def test_a_worker_dies_with_its_parent(self, tmp_path, hanging):
        """A notebook kernel restarted (or killed) mid-replay: its worker, in a session of its own, dies with it."""
        parent_script = textwrap.dedent(
            f"""
            import pickle, sys
            from pathlib import Path
            from environments.shared.reporting import media_runtime

            media_runtime.REPLAY_WORKER_MODULE = "hanging_replay_worker"
            request = pickle.loads(Path({str(self._request_file(tmp_path))!r}).read_bytes())
            out = Path({str(tmp_path / "replays")!r})
            out.mkdir()
            media_runtime.run_replay_worker(request, replays_out=out, timeout_s=600)
            """
        )
        parent = subprocess.Popen([sys.executable, "-c", parent_script], env=hanging["env"])
        try:
            deadline = time.monotonic() + 120
            while not hanging["pid_file"].exists() and time.monotonic() < deadline:
                assert parent.poll() is None, "the parent ended before its worker started recording"
                time.sleep(0.1)
            worker = int(hanging["pid_file"].read_text())
            assert _alive(worker)
            parent.send_signal(signal.SIGKILL)
            parent.wait(timeout=30)
            deadline = time.monotonic() + 30
            while _alive(worker) and time.monotonic() < deadline:
                time.sleep(0.1)
            assert not _alive(worker), "the worker outlived its parent"
        finally:
            if parent.poll() is None:
                parent.kill()
                parent.wait()
            if hanging["pid_file"].exists():
                with contextlib.suppress(ProcessLookupError, ValueError):
                    os.kill(int(hanging["pid_file"].read_text()), signal.SIGKILL)


class TestRegenerateStageMedia:
    @pytest.mark.parametrize("status", ["complete", "partial", "failed"])
    def test_repair_refuses_a_layout_marker_added_after_sealing(self, tmp_path, status):
        from environments.shared.result_bundle import ResultBundleError, write_artifact_manifest

        stage = tmp_path / "01_hold"
        _stage_inputs(stage)
        provenance = tmp_path / "provenance.json"
        provenance.write_text('{"run_id":"legacy"}', encoding="utf-8")
        _judge(stage, _mock_species(), generate_graphs=False, record_videos=False)
        write_artifact_manifest(tmp_path, status=status)
        provenance.write_text('{"run_id":"legacy","report_layout":"run/v1"}', encoding="utf-8")
        with pytest.raises(ResultBundleError, match="mismatch: provenance.json"):
            regenerate_stage_media(_mock_species(), STAGE_CONFIG, 1, "ppo", stage, 42)
        assert not (tmp_path / "reports").exists()

    def test_repair_of_a_sealed_run_only_changes_its_reports(self, tmp_path):
        from environments.shared.result_bundle import verify_artifact_manifest, write_artifact_manifest

        run = tmp_path / "run"
        stage = run / "01_hold"
        _stage_inputs(stage)
        (run / "provenance.json").write_text('{"run_id":"run","report_layout":"run/v1"}')
        _judge(stage, _mock_species(), generate_graphs=False, record_videos=False)
        write_artifact_manifest(run, status="complete")
        before = {path: path.read_bytes() for path in run.rglob("*") if path.is_file()}

        def record(*args, output_dir, label, **kwargs):
            (Path(output_dir) / f"{label}.mp4").write_bytes(b"video")

        with _inline_recorder(VELOCIRAPTOR_MONGOLIENSIS, MagicMock(side_effect=record)):
            regenerate_stage_media(_mock_species(), STAGE_CONFIG, 1, "ppo", stage, 42, replay_isolation="inline")
        assert missing_stage_media(stage) == ()
        assert (run / "reports/01_hold/replays/selected.mp4").is_file()
        assert (run / "reports/01_hold/figures/training_curves.png").is_file()
        assert (run / "reports/01_hold/media_status.json").is_file()
        assert {path: path.read_bytes() for path in before} == before
        verify_artifact_manifest(run)

    def test_repair_does_not_roll_a_missing_trace_into_evidence(self, tmp_path):
        from environments.shared.file_io import sha256_file
        from environments.shared.reporting.stage_artifacts import write_command_tracking_figures

        stage = tmp_path / "02_locomote"
        _stage_inputs(stage)
        (tmp_path / "provenance.json").write_text('{"report_layout":"run/v1"}')
        handoff = {
            "checkpoint": "best_model.zip",
            "checkpoint_sha256": sha256_file(stage / "models/best_model.zip"),
            "normalization_sha256": sha256_file(stage / "models/best_model_vecnorm.pkl"),
        }
        with (
            patch("environments.shared.reporting.command_tracking_trace.roll_command_trace") as roll,
            patch("environments.shared.visualization.plot_command_tracking"),
            patch("environments.shared.visualization.plot_command_gate_progress"),
        ):
            write_command_tracking_figures(
                model_id=VELOCIRAPTOR_MONGOLIENSIS,
                stage=2,
                stage_config={"curriculum_kwargs": {"gate_kind": "command_tracking/v1"}},
                stage_dir=stage,
                figures_out=stage_layout.figures_dir(stage),
                report={"handoff": handoff},
                keep_trace=True,
            )
        roll.assert_not_called()
        assert not (stage / "command_tracking_trace.csv").exists()

    def _judged(self, tmp_path: Path) -> Path:
        stage_dir = tmp_path / "20261210_000000" / "01_hold"
        _stage_inputs(stage_dir)
        with _inline_recorder(VELOCIRAPTOR_MONGOLIENSIS):
            _judge(stage_dir, _mock_species(), replay_isolation="inline")
        return stage_dir

    def test_media_must_be_in_their_own_directories(self, tmp_path):
        assert missing_stage_media(tmp_path) == ("figures", "replays")
        (tmp_path / "training_curves.png").write_bytes(b"png")
        (tmp_path / "x_selected.mp4").write_bytes(b"mp4")
        assert missing_stage_media(tmp_path) == ("figures", "replays")
        stage = tmp_path / "new"
        (stage / "figures" / "training_history").mkdir(parents=True)
        (stage / "figures" / "training_history" / "01_outcomes.png").write_bytes(b"png")
        (stage / "replays").mkdir()
        (stage / "replays" / "x_selected_stance.csv").write_text("t\n")
        assert missing_stage_media(stage) == ("replays",)
        (stage / "replays" / "x_selected.mp4").write_bytes(b"mp4")
        assert missing_stage_media(stage) == ()

    def test_a_skipped_pair_is_only_retried_if_a_published_file_disappears(self, tmp_path):
        from environments.shared.reporting import run_index

        status = MediaStatus(tmp_path)
        (stage_layout.figures_dir(tmp_path, create=True) / "figure.png").write_bytes(b"png")
        status.finish("figures", {}, "done", files=["figures/figure.png"])
        status.finish("replays", {}, "warned", warnings=1, first_warning="no matched pair", files=[])
        assert missing_stage_media(tmp_path) == ()
        assert [code for code, _ in run_index.stage_media_gaps(tmp_path, None)] == ["warned"]
        status.finish("replays", {}, "warned", warnings=1, first_warning="skipped final", files=["selected.mp4"])
        assert missing_stage_media(tmp_path) == ("replays",)
        assert [code for code, _ in run_index.stage_media_gaps(tmp_path, None)] == ["missing"]

    def test_a_step_whose_last_attempt_did_not_finish_is_missing_whatever_it_left(self, tmp_path):
        (tmp_path / "figures").mkdir()
        (tmp_path / "figures" / "gate_progress.png").write_bytes(b"png")
        (tmp_path / "replays").mkdir()
        (tmp_path / "replays" / "x_selected.mp4").write_bytes(b"mp4")
        assert missing_stage_media(tmp_path) == ()
        status = MediaStatus(tmp_path)
        status.finish("figures", status.start("figures"), "failed", failed=["graphs"])
        status.finish("replays", status.start("replays"), "crashed", detail="the worker died of SIGSEGV")
        assert missing_stage_media(tmp_path) == ("figures", "replays")
        for outcome in ("timeout", "failed", "started"):
            status.finish("replays", {}, outcome)
            assert missing_stage_media(tmp_path) == ("figures", "replays"), outcome
        # Finished with a warning (a replay the recorder skipped): drawing again would skip it again.
        status.finish("figures", {}, "done")
        status.finish("replays", {}, "warned", warnings=1, first_warning="final replay skipped")
        assert missing_stage_media(tmp_path) == ()

    def test_a_judged_stage_gets_its_media_back_and_nothing_else_changes(self, tmp_path):
        import shutil

        stage_dir = self._judged(tmp_path)
        shutil.rmtree(stage_layout.figures_dir(stage_dir))
        assert missing_stage_media(stage_dir) == ("figures", "replays")
        before = {
            path.relative_to(stage_dir).as_posix(): path.read_bytes()
            for path in stage_dir.rglob("*")
            if path.is_file() and path.name != MEDIA_STATUS_FILENAME
        }

        def record_stage_video(*args: Any, output_dir: Path, label: str, **kwargs: Any) -> None:
            (Path(output_dir) / f"velociraptor_mongoliensis_anatomical_ppo_{label}.mp4").write_bytes(b"mp4")

        with _inline_recorder(VELOCIRAPTOR_MONGOLIENSIS, MagicMock(side_effect=record_stage_video)):
            record = regenerate_stage_media(
                _mock_species(), STAGE_CONFIG, 1, "ppo", stage_dir, 42, replay_isolation="inline"
            )
        assert missing_stage_media(stage_dir) == ()
        assert record["steps"]["figures"]["status"] == "done" and record["steps"]["replays"]["status"] == "done"
        after = {
            path.relative_to(stage_dir).as_posix(): path.read_bytes()
            for path in stage_dir.rglob("*")
            if path.is_file() and path.name != MEDIA_STATUS_FILENAME
        }
        added = sorted(set(after) - set(before))
        assert {name: after[name] for name in before} == before, "the verdict, summary and ledgers are untouched"
        assert all(name.startswith(("figures/", "replays/")) for name in added), added
        assert "replays/velociraptor_mongoliensis_anatomical_ppo_final.mp4" in added

    def test_only_the_asked_media_are_drawn(self, tmp_path):
        stage_dir = self._judged(tmp_path)
        with _inline_recorder(VELOCIRAPTOR_MONGOLIENSIS) as recorder:
            record = regenerate_stage_media(
                _mock_species(), STAGE_CONFIG, 1, "ppo", stage_dir, 42, figures=False, replay_isolation="inline"
            )
        assert recorder.call_count == 2
        assert record["steps"]["replays"]["status"] == "done"

    def test_a_stage_without_a_verdict_is_refused(self, tmp_path):
        stage_dir = tmp_path / "run" / "01_hold"
        _stage_inputs(stage_dir)
        with pytest.raises(ValueError, match="holds no gate verdict"):
            regenerate_stage_media(_mock_species(), STAGE_CONFIG, 1, "ppo", stage_dir, 42)
        assert not (stage_dir / MEDIA_STATUS_FILENAME).exists()

    def test_a_complete_run_is_refused_before_anything_is_written(self, tmp_path, monkeypatch):
        from environments.shared.result_bundle import ResultBundleError

        stage_dir = self._judged(tmp_path)
        (stage_dir.parent / "artifact_manifest.json").write_text(json.dumps({"status": "complete"}))
        media_status = (stage_dir / MEDIA_STATUS_FILENAME).read_bytes()
        with pytest.raises(ResultBundleError, match="whose result bundle is complete"):
            regenerate_stage_media(_mock_species(), STAGE_CONFIG, 1, "ppo", stage_dir, 42)
        # A provenance file inside the stage must not hide the sealed parent.
        (stage_dir / "provenance.json").write_text("{}")
        # However the stage directory is named: from inside it, as ".".
        monkeypatch.chdir(stage_dir)
        with pytest.raises(ResultBundleError, match="whose result bundle is complete"):
            regenerate_stage_media(_mock_species(), STAGE_CONFIG, 1, "ppo", Path("."), 42)
        # Passing a run root directly as a stage cannot bypass the guard either.
        (stage_dir.parent / "artifact_manifest.json").rename(stage_dir / "artifact_manifest.json")
        with pytest.raises(ResultBundleError, match="whose result bundle is complete"):
            regenerate_stage_media(_mock_species(), STAGE_CONFIG, 1, "ppo", stage_dir, 42)
        assert (stage_dir / MEDIA_STATUS_FILENAME).read_bytes() == media_status

    def test_a_stage_judged_on_another_task_is_refused_before_anything_is_written(self, tmp_path):
        from environments.shared.result_bundle import read_gate_verdict
        from environments.shared.task_fingerprint import stage_task_fingerprint

        stage_dir = tmp_path / "20261210_000000" / "01_hold"
        _stage_inputs(stage_dir)
        # The task the stage trained on, as training records it (the verdict takes its task digest from here).
        task = stage_task_fingerprint(VELOCIRAPTOR_MONGOLIENSIS, 1, stage_config=STAGE_CONFIG)["task_sha256"]
        (stage_dir / "stage_config.json").write_text(json.dumps({"task_fingerprint": {"task_sha256": task}}))
        with _inline_recorder(VELOCIRAPTOR_MONGOLIENSIS):
            _judge(stage_dir, _mock_species(), replay_isolation="inline")
        verdict = read_gate_verdict(stage_dir)
        assert verdict is not None and verdict["task_sha256"] == task
        media_status = (stage_dir / MEDIA_STATUS_FILENAME).read_bytes()
        edited = {**STAGE_CONFIG, "env_kwargs": {"sim_dt": 0.02}}
        with pytest.raises(
            StageConfigMismatchError, match=r"judged on another stage than this checkout configures \(task_sha256"
        ):
            regenerate_stage_media(_mock_species(), edited, 1, "ppo", stage_dir, 42, replay_isolation="inline")
        regated = {**STAGE_CONFIG, "curriculum_kwargs": {"gate_kind": "reward_and_length/v1", "min_avg_reward": 5}}
        with pytest.raises(StageConfigMismatchError, match="gate_sha256"):
            regenerate_stage_media(_mock_species(), regated, 1, "ppo", stage_dir, 42, replay_isolation="inline")
        assert (stage_dir / MEDIA_STATUS_FILENAME).read_bytes() == media_status

    def test_an_ancestor_record_is_no_stage_to_draw_media_for(self, tmp_path):
        import shutil

        stage_dir = self._judged(tmp_path)
        record = stage_dir.parent / "ancestors" / "hold"
        record.mkdir(parents=True)
        shutil.copy2(stage_dir / "gate_verdict.json", record / "gate_verdict.json")
        with pytest.raises(ValueError, match="is an ancestors/ record of a node reused from another run"):
            regenerate_stage_media(_mock_species(), STAGE_CONFIG, 1, "ppo", record, 42)
        assert [path.name for path in record.iterdir()] == ["gate_verdict.json"]

    def test_a_locomote_stage_keeps_its_command_trace(self, tmp_path, monkeypatch):
        """The command figures are drawn again from the trace the stage holds: it is neither removed nor re-rolled."""
        from types import SimpleNamespace

        from environments.shared.reporting import command_tracking_trace, stage_artifacts
        from environments.shared.stage_manifest import stage_dirname

        from .test_publish_cell import _judged_run, _run_dir

        run_dir = _run_dir(tmp_path, VELOCIRAPTOR_MONGOLIENSIS)
        configs = _judged_run(run_dir, VELOCIRAPTOR_MONGOLIENSIS, (1, 2))
        locomote = run_dir / stage_dirname(VELOCIRAPTOR_MONGOLIENSIS, 2)
        trace = locomote / command_tracking_trace.COMMAND_TRACKING_TRACE_CSV
        trace.write_text("step,commanded,achieved\n0,1.0,0.9\n", encoding="utf-8")
        before = {path.name: path.read_bytes() for path in locomote.iterdir() if path.is_file()}
        rolled: list[Any] = []
        monkeypatch.setattr(command_tracking_trace, "roll_command_trace", lambda *args, **kwargs: rolled.append(args))
        # The helpers' verdicts carry a stand-in task digest; the comparison itself is pinned above.
        monkeypatch.setattr(stage_artifacts, "_verdict_config_differences", lambda *args: [])
        species_cfg = SimpleNamespace(model_id=VELOCIRAPTOR_MONGOLIENSIS, env_class=StubEnv)
        regenerate_stage_media(species_cfg, configs[2], 2, "ppo", locomote, 42, replays=False)
        assert rolled == [], "no chart episode is rolled again"
        after = {path.name: path.read_bytes() for path in locomote.iterdir() if path.is_file()}
        assert {name: after[name] for name in before} == before, "the trace and every stage-root record are untouched"
        assert set(after) - set(before) == {MEDIA_STATUS_FILENAME}


def test_the_run_index_warns_of_a_media_step_that_did_not_finish(tmp_path, monkeypatch):
    from environments.shared.reporting import run_index

    from .result_bundle_helpers import _plant_identity
    from .test_run_index import _committed_entry, _state_run

    # The fake plant the run records is the model's current one (as in test_run_index), so the run is not stranded.
    monkeypatch.setattr(
        run_index,
        "_committed_plant",
        lambda model_id: None if model_id is None else _committed_entry(_plant_identity(model_id)),
    )

    # A judged run without a bundle whose checkpoints load on the current plant: a notebook session can re-enter it.
    run_dir, _ = _state_run("judged_no_bundle", tmp_path / "logs")
    stage = "stage1"
    status = MediaStatus(run_dir / stage)
    status.finish("figures", status.start("figures"), "done")
    status.start("replays", mode="process", timeout_s=600.0)
    index = run_index.build_run_index(run_dir)
    roles = {entry["path"]: entry["role"] for entry in index["files"]}
    assert roles[f"{stage}/{MEDIA_STATUS_FILENAME}"] == "media_status"
    (warning,) = [line for line in index["warnings"] if MEDIA_STATUS_FILENAME in line]
    assert warning.startswith(f"{stage}/{MEDIA_STATUS_FILENAME}: the replays step started at ")
    assert '`MODE = "repair"`' in warning and "before publishing" in warning
    # The page recommends repair before publishing.
    page = run_index.render_run_report(run_dir)
    (next_line,) = [line for line in page.splitlines() if line.startswith("Next:")]
    assert next_line.startswith(
        f'Next: first use `MODE = "repair"` with `RUN_ID = "{run_dir.name}"` to restore missing '
        f"figures or replays for `{stage}/`"
    )
    assert f'Then set `MODE = "publish"` and `RUN_ID = "{run_dir.name}"`' in next_line
    # A pair skipped for want of its statistics finished: no repair offered, and the next step is publishing.
    status.finish(
        "replays", {"status": "started"}, "warned", warnings=1, first_warning="final-checkpoint replay skipped"
    )
    (warning,) = [line for line in run_index.build_run_index(run_dir)["warnings"] if MEDIA_STATUS_FILENAME in line]
    assert "final-checkpoint replay skipped" in warning and "does not draw it again" in warning
    assert 'MODE = "repair"' not in warning
    (next_line,) = [line for line in run_index.render_run_report(run_dir).splitlines() if line.startswith("Next:")]
    assert next_line.startswith(f'Next: set `MODE = "publish"` and `RUN_ID = "{run_dir.name}"`')
    status.finish("replays", {"status": "started"}, "done")
    assert not [line for line in run_index.build_run_index(run_dir)["warnings"] if MEDIA_STATUS_FILENAME in line]


def _current_fixture_plant(monkeypatch: pytest.MonkeyPatch) -> None:
    """The fake plant the test runs record is each model's current one (as in test_run_index): no run is stranded."""
    from environments.shared.reporting import run_index

    from .result_bundle_helpers import _plant_identity
    from .test_run_index import _committed_entry

    monkeypatch.setattr(
        run_index,
        "_committed_plant",
        lambda model_id: None if model_id is None else _committed_entry(_plant_identity(model_id)),
    )


def test_a_notebook_judged_stage_without_media_or_record_is_sent_to_the_repair_first(tmp_path, monkeypatch):
    """A stage the notebook judged that holds neither its media nor a media_status.json (judged before the record
    existed, or cut off between its verdict and its figures) is unfinished: the repair cell redraws it."""
    from environments.shared.reporting import run_index, stage_layout

    from .test_run_index import _state_run

    _current_fixture_plant(monkeypatch)
    run_dir, _ = _state_run("judged_no_bundle", tmp_path / "logs")
    stage_dir = run_dir / "stage1"
    for path in [*stage_layout.figures_dir(stage_dir).iterdir(), *stage_layout.replays_dir(stage_dir).iterdir()]:
        path.unlink()
    index = run_index.build_run_index(run_dir)
    assert index["summary"]["unfinished_media"] == ["stage1"]
    (warning,) = [line for line in index["warnings"] if line.startswith("stage1/:")]
    assert "holds no figures and no replays and no media_status.json" in warning and '`MODE = "repair"`' in warning
    (next_line,) = [line for line in run_index.render_run_report(run_dir).splitlines() if line.startswith("Next:")]
    assert next_line.startswith(
        f'Next: first use `MODE = "repair"` with `RUN_ID = "{run_dir.name}"` to restore missing '
        "figures or replays for `stage1/`"
    )
    # A stage the command-line curriculum judged draws no replays: nothing is said of it.
    assert run_index.stage_media_gaps(stage_dir, "train_base.train_curriculum/x") == []


@pytest.mark.parametrize("closed", ["stranded", "reentry_refused"])
def test_a_run_no_session_re_enters_is_not_sent_to_the_repair(tmp_path, monkeypatch, closed):
    from environments.shared.reporting import run_index

    from .test_run_index import BRACHIOSAURUS_ALTITHORAX, _reappear, _state_run, _strand

    _current_fixture_plant(monkeypatch)
    run_dir, _ = _state_run("judged_no_bundle", tmp_path / "logs")
    status = MediaStatus(run_dir / "stage1")
    status.finish("figures", status.start("figures"), "done")
    status.finish("replays", status.start("replays"), "crashed", detail="the worker died of SIGSEGV")
    if closed == "stranded":
        _strand(run_dir, BRACHIOSAURUS_ALTITHORAX)
    else:
        _reappear(run_dir)
    index = run_index.build_run_index(run_dir)
    assert index["summary"][closed] is not None
    (warning,) = [line for line in index["warnings"] if MEDIA_STATUS_FILENAME in line]
    assert "the replays step ended crashed" in warning and run_index.CLOSED_RUN_MEDIA_NOTE in warning
    assert 'MODE = "repair"' not in warning
    assert not [line for line in run_index.render_run_report(run_dir).splitlines() if line.startswith("Next:")]


@pytest.mark.usefixtures("stable_provenance")
def test_a_run_whose_manifest_cannot_be_read_restores_it_before_any_repair(tmp_path, monkeypatch):
    from environments.shared.reporting import run_index

    from .test_run_index import _state_run

    _current_fixture_plant(monkeypatch)
    run_dir, _ = _state_run("bundle_unreadable", tmp_path / "logs")
    stage_dir = run_dir / "01_hold"
    (stage_layout.figures_dir(stage_dir, create=True) / "training_curves.png").write_bytes(b"figure")
    status = MediaStatus(stage_dir)
    status.finish("figures", status.start("figures"), "done")
    status.finish("replays", status.start("replays"), "timeout", detail="no frame rendered for 600 s")
    index = run_index.build_run_index(run_dir)
    assert index["summary"]["state"] == run_index.BUNDLE_UNREADABLE
    (warning,) = [line for line in index["warnings"] if MEDIA_STATUS_FILENAME in line]
    assert run_index.UNREADABLE_BUNDLE_MEDIA_NOTE in warning and 'MODE = "repair"' not in warning


def test_a_stage_an_ancestor_record_stands_for_is_not_sent_to_the_repair(tmp_path, monkeypatch):
    """The run's own stage directory beside an ancestors/ record is not published, and the repair cell skips it."""
    from environments.shared.reporting import run_index

    from .result_bundle_helpers import _write_ancestor_record
    from .test_run_index import BRACHIOSAURUS_ALTITHORAX, _state_run

    _current_fixture_plant(monkeypatch)
    run_dir, _ = _state_run("judged_no_bundle", tmp_path / "logs")
    status = MediaStatus(run_dir / "stage1")
    status.finish("figures", status.start("figures"), "done")
    status.start("replays", mode="process", timeout_s=600.0)
    _write_ancestor_record(run_dir, 1, model_id=BRACHIOSAURUS_ALTITHORAX)
    index = run_index.build_run_index(run_dir)
    assert [node.get("own_dir") for node in index["summary"]["nodes"]] == ["stage1"]
    assert index["summary"]["unfinished_media"] == []
    (warning,) = [line for line in index["warnings"] if MEDIA_STATUS_FILENAME in line]
    assert run_index.NOT_PUBLISHED_MEDIA_NOTE in warning and 'MODE = "repair"' not in warning
    page = run_index.render_run_report(run_dir)
    assert 'MODE = "repair"' not in page


@pytest.mark.usefixtures("stable_provenance")
def test_the_run_index_offers_no_repair_for_a_complete_run(tmp_path):
    """A complete bundle is immutable, so the repair cell refuses the run: the warning says it keeps its media."""
    from environments.shared.reporting import run_index
    from environments.shared.result_bundle import read_bundle_status
    from environments.shared.stage_manifest import stage_dirname

    from .test_publish_cell import _judged_run, _namespace, _publish, _run_dir

    model_id = VELOCIRAPTOR_MONGOLIENSIS
    run_dir = _run_dir(tmp_path, model_id, run_id="20261209_184126")
    configs = _judged_run(run_dir, model_id, (1,))
    stage_dir = run_dir / stage_dirname(model_id, 1)
    (stage_layout.figures_dir(stage_dir, create=True) / "training_curves.png").write_bytes(b"figure")
    status = MediaStatus(stage_dir)
    status.finish("figures", status.start("figures"), "done")
    status.finish("replays", status.start("replays"), "crashed", detail="the worker died of SIGSEGV")
    _publish(_namespace(run_dir, model_id, "hold", configs))
    assert read_bundle_status(run_dir) == "complete"
    (warning,) = [line for line in run_index.build_run_index(run_dir)["warnings"] if MEDIA_STATUS_FILENAME in line]
    assert "the replays step ended crashed: the worker died of SIGSEGV" in warning
    assert "a complete bundle is immutable" in warning and "the run keeps the media it has" in warning
    assert 'MODE = "repair"' not in warning
