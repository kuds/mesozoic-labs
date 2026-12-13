"""The child process a stage's replays render in (:func:`~.media_runtime.run_replay_worker`).

``python -m environments.shared.reporting.replay_worker REQUEST`` reads the
pickled request the parent wrote, records the stage's replays with
``stage_artifacts._record_stage_replays`` into the request's own output
directory, and writes two records beside the request:

* ``progress.json``, rewritten each time the recorder returns for a replay,
  listing that replay's files, so a replay cut short by a crash or the
  parent's timeout is never listed and never published;
* ``heartbeat.json``, rewritten at most every few seconds while frames are
  rendered and files written: the count of progress calls so far, which
  the parent watches, so a slow software renderer (hours for a heavy model
  on two CPUs) runs to the end and only one that stops making progress is
  killed;
* ``result.json`` at the end: ``done``, or ``plant_incompatible`` with the
  message of the :class:`~environments.shared.plant_contract.PlantCompatibilityError`
  the parent raises again, or ``error`` with the message of anything else
  that escaped; the number of warnings the recorder logged, with the first
  one; and ``replay_error``, the error of a replay that raised and was
  caught (the step is then ``failed``, to record again, not ``warned``).

It logs to its standard output, one ``LEVEL name: message`` line each, which
the parent repeats through its own logger.  Nothing here decides anything:
it is the in-process recorder, moved into a process of its own.

The child runs in a session of its own (so the parent can kill it with its
ffmpeg encoder), which also puts it out of reach of a kill aimed at the
parent's process group, such as a notebook kernel's restart.  So, when the
request names its parent (``parent_pid``, as the parent always does), the
child guards itself before it renders anything (:func:`_guard_child`): on
Linux it asks to be killed when its parent dies (and exits at once if the
parent is already gone) and makes itself the one an out-of-memory kill
picks; it ends itself a minute past the request's timeout without progress
if nobody has killed it by then (every heartbeat moves that deadline on);
and a native crash, that deadline, or the parent's SIGUSR1 before it kills a
child it takes for hung (POSIX) dumps the Python stack into the log the
parent keeps.
"""

from __future__ import annotations

import faulthandler
import logging
import os
import pickle
import signal
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from ..file_io import atomic_write_json
from ..sb3_runtime import configure_tensorboard
from .media_runtime import WarningCounter


def _import_object(module_name: str, qualname: str) -> Any:
    import importlib

    target: Any = importlib.import_module(module_name)
    for part in qualname.split("."):
        target = getattr(target, part)
    return target


#: How long past the request's timeout without progress the child waits for its parent's kill before it ends itself.
_SELF_DEADLINE_MARGIN_S = 60.0
#: ``prctl``'s ``PR_SET_PDEATHSIG`` (``<linux/prctl.h>``).
_PR_SET_PDEATHSIG = 1
#: The least time between two ``heartbeat.json`` writes (and self-deadline moves).
HEARTBEAT_INTERVAL_S = 2.0


def _arm_self_deadline(request: dict[str, Any]) -> None:
    """(Re)start the countdown after which this child ends itself: the request's timeout plus a margin."""
    timeout_s = request.get("timeout_s")
    if isinstance(request.get("parent_pid"), int) and isinstance(timeout_s, (int, float)) and timeout_s > 0:
        faulthandler.dump_traceback_later(float(timeout_s) + _SELF_DEADLINE_MARGIN_S, exit=True)


class _Heartbeat:
    """Counts the recorder's progress calls; writes the count to ``heartbeat.json`` at most every few seconds."""

    def __init__(self, request: dict[str, Any]) -> None:
        self.request = request
        path = request.get("heartbeat_path")
        self.path = Path(path) if path else None
        self.beats = 0
        self._last = float("-inf")

    def __call__(self, *, force: bool = False) -> None:
        self.beats += 1
        now = time.monotonic()
        if not force and now - self._last < HEARTBEAT_INTERVAL_S:
            return
        self._last = now
        _arm_self_deadline(self.request)
        if self.path is not None:
            try:
                atomic_write_json(self.path, {"beats": self.beats})
            except OSError:
                pass


def _guard_child(request: dict[str, Any]) -> None:
    """Tie this child to the parent *request* names: never outlive it, never hang past its timeout.  Never raises.

    A no-op for a request without ``parent_pid`` (one run in a test's own process).
    """
    parent_pid = request.get("parent_pid")
    if not isinstance(parent_pid, int):
        return
    if sys.platform.startswith("linux"):
        try:
            import ctypes

            libc = ctypes.CDLL(None, use_errno=True)
            libc.prctl(_PR_SET_PDEATHSIG, int(signal.SIGKILL), 0, 0, 0)
        except (OSError, AttributeError):
            pass
        # The child renders and buffers the frames, so when memory runs out it is the one to go, not the caller.
        try:
            Path("/proc/self/oom_score_adj").write_text("1000", encoding="ascii")
        except OSError:
            pass
        # A parent that died before the death signal was asked for never sends it.  Linux only: there the parent
        # starts this process itself, while elsewhere a launcher can stand between them (a Windows venv's
        # python.exe starts the base interpreter as its own child), and the self-deadline below covers that case.
        if os.getppid() != parent_pid:
            print(
                f"replay worker: the process that asked for these replays (pid {parent_pid}) is gone; exiting",
                file=sys.stderr,
                flush=True,
            )
            os._exit(1)
    # A native crash dumps the Python stack into the log the parent keeps (stderr goes to the same file), and a
    # child its parent never killed (the parent gone, off Linux) ends itself once it has made no progress for the
    # timeout and a margin.
    faulthandler.enable()
    # A child its parent takes for hung is asked for its stack before it is killed
    # (media_runtime._dump_worker_stack), so a hang leaves where it hung in the log too.
    if hasattr(signal, "SIGUSR1"):
        faulthandler.register(signal.SIGUSR1, all_threads=True)
    _arm_self_deadline(request)


def main(argv: list[str] | None = None) -> int:
    """Record the replays *argv*'s request names; the exit code is 0 unless the request could not be read."""
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 1:
        print("usage: python -m environments.shared.reporting.replay_worker REQUEST", file=sys.stderr)
        return 2
    logging.basicConfig(level=logging.INFO, stream=sys.stdout, format="%(levelname)s %(name)s: %(message)s", force=True)
    configure_tensorboard()
    request: dict[str, Any] = pickle.loads(Path(args[0]).read_bytes())
    _guard_child(request)
    result_path = Path(request["result_path"])
    progress_path = Path(request["progress_path"])
    output_dir = Path(request["output_dir"])
    counter = WarningCounter()
    logging.getLogger().addHandler(counter)
    recorded: list[dict[str, Any]] = []
    heartbeat = _Heartbeat(request)
    replay_errors: list[str] = []

    def on_recorded(label: str) -> None:
        listed = {name for entry in recorded for name in entry["files"]}
        files = sorted(
            path.name
            for path in output_dir.iterdir()
            if path.is_file() and not path.name.startswith(".") and path.name not in listed
        )
        recorded.append({"label": label, "files": files})
        atomic_write_json(progress_path, {"recorded": recorded})
        heartbeat(force=True)

    def finish(status: str, message: str | None = None) -> None:
        record: dict[str, Any] = {
            "status": status,
            "message": message,
            "warnings": counter.count,
            "first_warning": counter.first,
        }
        if replay_errors:
            record["replay_error"] = replay_errors[0]
        atomic_write_json(result_path, record)

    from ..model_id import ModelId
    from ..plant_contract import PlantCompatibilityError
    from .stage_artifacts import _record_stage_replays

    try:
        species, embodiment = request["model_id"]
        species_cfg = SimpleNamespace(
            model_id=ModelId(species, embodiment), env_class=_import_object(*request["env_class"])
        )
        _record_stage_replays(
            species_cfg=species_cfg,
            stage_config=request["stage_config"],
            stage=request["stage"],
            algorithm=request["algorithm"],
            stage_dir=Path(request["stage_dir"]),
            replays_out=output_dir,
            model_dir=Path(request["model_dir"]),
            seed=int(request["seed"]),
            stage_results={},
            allow_legacy_plant=bool(request["allow_legacy_plant"]),
            on_recorded=on_recorded,
            on_progress=heartbeat,
            on_failed=replay_errors.append,
        )
    except PlantCompatibilityError as exc:
        finish("plant_incompatible", str(exc))
        return 0
    except BaseException as exc:
        logging.getLogger(__name__).error("The replay worker failed", exc_info=True)
        finish("error", f"{type(exc).__name__}: {exc}")
        return 1
    finish("done")
    return 0


if __name__ == "__main__":
    code = main()
    # Out without the interpreter's teardown: the records are written and every replay's encoder has exited, and a
    # renderer's exit hook (mujoco.egl's eglTerminate) that crashed now would read as a crash of a finished worker.
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)
