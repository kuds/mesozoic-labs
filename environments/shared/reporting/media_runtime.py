"""Where and how a stage's replays render, and the breadcrumbs the media steps leave.

Between 2026-12-05 and 2026-12-10 every SB3 notebook run whose Colab runtime
had no GPU stopped right after its gate: ``gate_verdict.json`` and
``stage_summary.txt`` were written, and nothing after them, no figure, no
replay, no bundle (eight runs on four commits; every GPU runtime of those
days published both about a minute after its gate).  The figures and replays
were staged locally and published together on exit, so whatever stopped the
process during the replays took the figures with it, and nothing on Drive
said how far the step had got.  A Python exception there is caught and
logged (and the figures would have published), so the process died or hung:
a native crash of the renderer, an out-of-memory kill or the runtime's end.
The exact cause on Colab's CPU image was not reproduced (a local emulation of
the notebook's EGL setup on two CPUs raised a catchable error or rendered
through Mesa).

This module keeps that from costing anything but the replays:

* the replays render in a child process (:func:`run_replay_worker`, running
  :mod:`~environments.shared.reporting.replay_worker`) watched for progress,
  so a renderer that crashes, is killed or hangs ends the child and the
  caller carries on: the figures are already published
  (``generate_stage_artifacts`` publishes them first), the replays that
  finished are kept, and the step's outcome is recorded.  The child is
  killed only when it has rendered no frame and written no file for the
  timeout, never for being slow: in software (OSMesa or Mesa's EGL, no GPU)
  a heavy model's replays take hours on two CPUs (the robot Compsognathus,
  about 4 s per hold or recover step with its three camera views), and a
  fixed deadline would throw them all away;
* :class:`MediaStatus` writes ``media_status.json`` beside the stage's media
  before each media step and again with its outcome: the renderer, the CPU
  count and the memory at the start of the step, then ``done``, ``warned``,
  ``failed``, ``partial``, ``timeout`` or ``crashed`` with the child's exit code.  A step whose record
  still says ``started`` is one the process did not survive.  Each step keeps
  its last attempt's record.  :func:`unfinished_media_steps` reads it back
  for the run index's warnings and the SB3 notebook's media repair cell.

``MESOZOIC_REPLAY_ISOLATION`` selects the mode when the caller does not:
``process`` (the default) or ``inline``, the replays in the calling process,
as before, which the test suite sets (``conftest.py``) because its tests patch
``record_stage_video`` in the calling process.  ``MESOZOIC_REPLAY_TIMEOUT_S``
overrides the child's timeout without progress (:data:`DEFAULT_REPLAY_TIMEOUT_S`).
"""

from __future__ import annotations

import contextlib
import json
import logging
import math
import os
import pickle
import platform
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Mapping

from ..file_io import atomic_copy, atomic_write_json, read_json_object
from ..run_layout import MEDIA_STATUS_FILENAME as MEDIA_STATUS_FILENAME
from . import stage_layout

logger = logging.getLogger(__name__)

#: Its schema tag.
MEDIA_STATUS_SCHEMA = "media_status/v1"

#: The environment variable selecting where replays render when the caller does not say.
REPLAY_ISOLATION_ENV = "MESOZOIC_REPLAY_ISOLATION"
#: The environment variable overriding the replay child's timeout without progress, in seconds.
REPLAY_TIMEOUT_ENV = "MESOZOIC_REPLAY_TIMEOUT_S"
#: Replays render in a child process: a crash, kill or hang there costs the replays only.
ISOLATION_PROCESS = "process"
#: Replays render in the calling process, as they did before the child existed.
ISOLATION_INLINE = "inline"
ISOLATION_MODES = (ISOLATION_PROCESS, ISOLATION_INLINE)

#: The replay child's timeout without progress: how long it may go without rendering a frame or writing a file
#: before it is taken for hung and killed.  There is no limit on the whole: a stage's two replays (up to 1,000 steps
#: each, three camera views on a hold or recover stage) take about a minute on a Colab GPU, minutes in software on two
#: CPUs for most models and hours for the heaviest (the robot Compsognathus renders a hold step in about 4 s,
#: 2026-12-10).  The slowest step measured is far inside ten minutes, which covers the child's start (imports, model
#: loads, the renderer's first frame) and its largest encode too.
DEFAULT_REPLAY_TIMEOUT_S = 600.0
#: The longest timeout accepted: a week.
MAX_REPLAY_TIMEOUT_S = 7 * 86400.0
#: The longest the parent waits between two looks at the child's heartbeat.
_WATCH_INTERVAL_S = 5.0

#: The module the replay child runs (``python -m``); a test points it at a stand-in to crash or hang on purpose.
REPLAY_WORKER_MODULE = "environments.shared.reporting.replay_worker"

#: How much of a failed child's log is repeated in the warning (the whole log goes to the debug log).
_LOG_TAIL_LINES = 40
#: The levels a worker log line starts with (the worker's logging format), and the parent level each maps to.
_WORKER_LEVELS = {
    "DEBUG": logging.DEBUG,
    "INFO": logging.INFO,
    "WARNING": logging.WARNING,
    "ERROR": logging.ERROR,
    "CRITICAL": logging.CRITICAL,
}


class WarningCounter(logging.Handler):
    """Counts the warnings logged while a media step runs, keeping the first (with its exception)."""

    def __init__(self) -> None:
        super().__init__(level=logging.WARNING)
        self.count = 0
        self.first: str | None = None

    def emit(self, record: logging.LogRecord) -> None:
        self.count += 1
        if self.first is None:
            message = record.getMessage()
            if record.exc_info and record.exc_info[1] is not None:
                error = record.exc_info[1]
                message = f"{message} {type(error).__name__}: {error}"
            self.first = message


@contextlib.contextmanager
def counting_warnings() -> Iterator[WarningCounter]:
    """A :class:`WarningCounter` on the root logger for the block (a library logger reaches it by propagation)."""
    counter = WarningCounter()
    root = logging.getLogger()
    root.addHandler(counter)
    try:
        yield counter
    finally:
        root.removeHandler(counter)


def resolve_replay_isolation(mode: str | None = None) -> str:
    """*mode*, else ``MESOZOIC_REPLAY_ISOLATION``, else :data:`ISOLATION_PROCESS`; refuses any other value."""
    chosen = mode if mode is not None else os.environ.get(REPLAY_ISOLATION_ENV, "").strip() or ISOLATION_PROCESS
    if chosen not in ISOLATION_MODES:
        source = "replay_isolation" if mode is not None else REPLAY_ISOLATION_ENV
        raise ValueError(f"{source} must be one of {', '.join(ISOLATION_MODES)}, not {chosen!r}")
    return chosen


def resolve_replay_timeout(timeout_s: float | None = None) -> float:
    """The replay child's timeout without progress: *timeout_s*, else ``MESOZOIC_REPLAY_TIMEOUT_S``, else
    :data:`DEFAULT_REPLAY_TIMEOUT_S`.

    Refuses anything but a finite number of seconds above zero and at most
    :data:`MAX_REPLAY_TIMEOUT_S`.
    """
    if timeout_s is None:
        raw = os.environ.get(REPLAY_TIMEOUT_ENV, "").strip()
        try:
            timeout_s = float(raw) if raw else DEFAULT_REPLAY_TIMEOUT_S
        except ValueError:
            raise ValueError(f"{REPLAY_TIMEOUT_ENV} must be a number of seconds, not {raw!r}") from None
    try:
        seconds = float(timeout_s)
    except (TypeError, ValueError):
        raise ValueError(f"the replay timeout must be a number of seconds, not {timeout_s!r}") from None
    if not (math.isfinite(seconds) and 0 < seconds <= MAX_REPLAY_TIMEOUT_S):
        raise ValueError(
            f"the replay timeout must be more than 0 and at most {MAX_REPLAY_TIMEOUT_S:.0f} s (a week), "
            f"not {timeout_s!r}"
        )
    return seconds


def resolve_replay_settings(mode: str | None = None, timeout_s: float | None = None) -> tuple[str, float | None]:
    """The replay mode and, in a child process, its timeout: :func:`resolve_replay_isolation` and
    :func:`resolve_replay_timeout`, the timeout only for :data:`ISOLATION_PROCESS` (``None`` inline).

    Callers resolve these before anything is judged or written, so a mistyped
    ``MESOZOIC_REPLAY_ISOLATION`` or ``MESOZOIC_REPLAY_TIMEOUT_S`` is refused
    up front rather than after a verdict.
    """
    chosen = resolve_replay_isolation(mode)
    return chosen, (resolve_replay_timeout(timeout_s) if chosen == ISOLATION_PROCESS else None)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _meminfo_mb() -> dict[str, float]:
    """``MemTotal`` and ``MemAvailable`` from ``/proc/meminfo`` in MB, or nothing off Linux."""
    values: dict[str, float] = {}
    try:
        with open("/proc/meminfo", encoding="ascii") as handle:
            for line in handle:
                key, _, rest = line.partition(":")
                if key in ("MemTotal", "MemAvailable"):
                    values[key] = round(int(rest.split()[0]) / 1024.0, 1)
    except (OSError, ValueError, IndexError):
        return {}
    return {"mem_total_mb": values["MemTotal"], "mem_available_mb": values["MemAvailable"]} if len(values) == 2 else {}


def _process_memory_mb() -> dict[str, float]:
    """This process's resident memory now and at its peak (``VmRSS``, ``VmHWM``) in MB, or nothing off Linux."""
    names = {"VmRSS": "process_rss_mb", "VmHWM": "process_peak_rss_mb"}
    values: dict[str, float] = {}
    try:
        with open("/proc/self/status", encoding="ascii") as handle:
            for line in handle:
                key, _, rest = line.partition(":")
                if key in names:
                    values[names[key]] = round(int(rest.split()[0]) / 1024.0, 1)
    except (OSError, ValueError, IndexError):
        return {}
    return values


def _gpu_visible() -> bool | None:
    """Whether an NVIDIA GPU is visible (``nvidia-smi -L`` lists one); ``None`` when that cannot be told."""
    if shutil.which("nvidia-smi") is None:
        return False
    try:
        probe = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, timeout=20, check=False)
    except (OSError, subprocess.SubprocessError):
        return None
    return probe.returncode == 0 and "GPU" in probe.stdout


def describe_host(host: Mapping[str, Any]) -> str:
    """One line for a person: the renderer, the GPU, the CPUs and the memory a :func:`host_snapshot` records."""
    gpu = {True: "a GPU visible", False: "no GPU", None: "GPU unknown"}[host.get("gpu_visible")]
    cpus = host.get("usable_cpus") or host.get("cpu_count")
    parts = [f"MUJOCO_GL={host.get('mujoco_gl') or 'unset'}", gpu, f"{cpus} CPUs"]
    if host.get("mem_available_mb") is not None and host.get("mem_total_mb") is not None:
        parts.append(f"{host['mem_available_mb'] / 1024:.1f} of {host['mem_total_mb'] / 1024:.1f} GB RAM free")
    return ", ".join(parts)


def host_snapshot() -> dict[str, Any]:
    """The renderer and the host the media steps run on, for :class:`MediaStatus` (report only)."""
    try:
        usable_cpus: int | None = len(os.sched_getaffinity(0))  # type: ignore[attr-defined]
    except (AttributeError, OSError):
        usable_cpus = None
    snapshot: dict[str, Any] = {
        "mujoco_gl": os.environ.get("MUJOCO_GL"),
        "pyopengl_platform": os.environ.get("PYOPENGL_PLATFORM"),
        "gpu_visible": _gpu_visible(),
        "cpu_count": os.cpu_count(),
        "usable_cpus": usable_cpus,
        "platform": platform.platform(),
        "python": platform.python_version(),
    }
    snapshot.update(_meminfo_mb())
    snapshot.update(_process_memory_mb())
    return snapshot


class MediaStatus:
    """The stage's ``media_status.json``: each media step's start and outcome, written as it happens.

    Nothing gates on it: the run index warns of a step it shows unfinished,
    and the SB3 notebook's media repair cell prints it. Each update is atomic and immediate, so
    a record left at ``started`` survives the process that wrote it.  A
    failure to write it is logged and never stops a media step.
    """

    def __init__(self, stage_dir: "str | Path") -> None:
        self._stage_dir = stage_dir
        self.path = stage_layout.reports_dir(stage_dir) / MEDIA_STATUS_FILENAME

    def _write(self, step: str, entry: Mapping[str, Any]) -> None:
        try:
            if stage_layout.reports_dir(self._stage_dir) != self.path.parent:
                raise ValueError(f"Report layout changed during rendering for {self._stage_dir}")
            record = read_json_object(self.path) or {}
            if record.get("schema") != MEDIA_STATUS_SCHEMA or not isinstance(record.get("steps"), dict):
                record = {"schema": MEDIA_STATUS_SCHEMA, "steps": {}}
            record["steps"][step] = dict(entry)
            atomic_write_json(self.path, record, indent=2, sort_keys=False, allow_nan=False, default=str)
        except Exception:
            logger.warning("Could not write %s for the %s step", self.path, step, exc_info=True)

    def start(self, step: str, **details: Any) -> dict[str, Any]:
        """Record that *step* is starting (with the host now); returns the entry to pass to :meth:`finish`."""
        entry: dict[str, Any] = {"status": "started", "started_at": _utc_now(), **details, "host": host_snapshot()}
        logger.info("Media step %s starting: %s", step, json.dumps(entry["host"], default=str))
        self._write(step, entry)
        return entry

    def finish(self, step: str, entry: Mapping[str, Any], status: str, **details: Any) -> None:
        """Record *step*'s outcome over the entry :meth:`start` returned."""
        final = {**entry, **details, "status": status, "finished_at": _utc_now()}
        final["process_memory_at_finish"] = _process_memory_mb()
        self._write(step, final)

    def finish_publication(
        self, step: str, entry: Mapping[str, Any], publication: stage_layout.Publication, rendered: Mapping[str, Any]
    ) -> dict[str, Any]:
        """Record and return the published outcome, preserving any renderer failure."""
        outcome = dict(rendered)
        # The v1 format lists replay basenames and figure paths relative to the media root.
        outcome["files"] = [Path(name).name if step == "replays" else name for name in publication.files]
        if publication.failed:
            outcome["publish_failed"] = publication.failed
            if outcome["status"] in ("done", "warned"):
                outcome["status"] = "partial" if publication.files else "failed"
                outcome["detail"] = "could not publish " + ", ".join(publication.failed)
        self.finish(step, entry, **outcome)
        return outcome


def read_media_status(stage_dir: "str | Path") -> dict[str, Any] | None:
    """The stage's ``media_status.json`` record, or ``None`` when it holds none (or not a ``media_status/v1`` one)."""
    return read_media_status_in(stage_layout.reports_dir(stage_dir))


def read_media_status_in(directory: Path) -> dict[str, Any] | None:
    """Read a status record in an already resolved stage report directory."""
    record = read_json_object(directory / MEDIA_STATUS_FILENAME)
    if record is None or record.get("schema") != MEDIA_STATUS_SCHEMA or not isinstance(record.get("steps"), dict):
        return None
    return record


#: The outcomes that leave a step's media to draw again: the SB3 notebook's repair mode
#: (``stage_artifacts.missing_stage_media``) redraws these.  ``warned`` is not one: the step finished, and the pair
#: it skipped for want of its statistics would be skipped again (a replay that raised is ``failed``).
UNFINISHED_MEDIA_STATUSES = frozenset({"started", "failed", "timeout", "crashed", "partial", "missing"})


def media_coverage(stage_dir: "str | Path") -> dict[str, str]:
    """Resolve the stage's layout and check the published media against its last attempt."""
    directory = stage_layout.reports_dir(stage_dir)
    coverage, _ = media_inventory_in(directory, read_media_status_in(directory))
    return coverage


def media_inventory_in(directory: Path, record: Mapping[str, Any] | None) -> tuple[dict[str, str], list[str]]:
    """Return the media outcomes and missing recorded outputs relative to the media directory.

    A failed or interrupted attempt takes precedence over older files. Legacy
    runs without a file inventory retain the original presence-based check.
    Compare names from disk, so a damaged record never directs a read outside
    the media tree.
    """
    steps = record.get("steps", {}) if record else {}
    files = {
        "figures": {path.relative_to(directory).as_posix() for path in stage_layout.iter_figure_files_in(directory)},
        "replays": {path.name for path in stage_layout.iter_replay_files_in(directory)},
    }
    coverage: dict[str, str] = {}
    missing: list[str] = []
    for step, suffix in (("figures", ".png"), ("replays", ".mp4")):
        entry = steps.get(step)
        status = entry.get("status") if isinstance(entry, dict) else None
        expected = entry.get("files") if isinstance(entry, dict) else None
        absent = (
            [name for name in expected if not isinstance(name, str) or name not in files[step]]
            if isinstance(expected, list)
            else []
        )
        for name in absent:
            # Do not turn untrusted paths into links or paths outside this stage.
            if not isinstance(name, str) or not name or ".." in Path(name).parts or Path(name).anchor or "\\" in name:
                continue
            if step == "replays" and Path(name).name == name:
                missing.append(f"{stage_layout.REPLAYS_DIRNAME}/{name}")
            elif step == "figures":
                missing.append(name)
        if isinstance(status, str) and status in UNFINISHED_MEDIA_STATUSES:
            coverage[step] = status
        elif status == "warned" and expected == []:
            # No matched pair could render. Retrying would skip the same checkpoints.
            coverage[step] = "warned"
        elif not any(name.endswith(suffix) for name in files[step]):
            coverage[step] = "missing"
        elif absent:
            coverage[step] = "partial"
        else:
            coverage[step] = "warned" if status == "warned" else "done"
    return coverage, missing


def unfinished_media_entries(record: "Mapping[str, Any] | None") -> list[tuple[str, str]]:
    """``(status, line)`` for each media step *record* shows did not finish cleanly; empty when each one is ``done``.

    A step still ``started`` is one the process did not survive (or one
    still running while the record is read); ``warned`` (the replays: the
    recorder finished, but skipped a pair it had no statistics for) carries
    the first warning; ``failed`` (a replay that raised among them),
    ``timeout`` and ``crashed`` the step's detail, or the figure groups that
    failed.  The status says whether the SB3 notebook's repair mode
    draws the step again (:data:`UNFINISHED_MEDIA_STATUSES`) or not
    (``warned``).
    """
    entries: list[tuple[str, str]] = []
    steps = record.get("steps") if isinstance(record, Mapping) else None
    for step, entry in sorted(steps.items()) if isinstance(steps, Mapping) else ():
        if not isinstance(entry, Mapping) or entry.get("status") == "done":
            continue
        status = str(entry.get("status"))
        if status == "warned":
            line = f"the {step} step finished with {entry.get('warnings')} warning(s), the first: {entry.get('first_warning')}"
        elif status == "started":
            line = (
                f"the {step} step started at {entry.get('started_at')} and recorded no outcome: the process ended "
                "during it (or it is still running)"
            )
        else:
            failed = entry.get("failed")
            detail = entry.get("detail") or (
                ", ".join(str(part) for part in failed) if isinstance(failed, list) else ""
            )
            line = f"the {step} step ended {status}" + (f": {detail}" if detail else "")
        entries.append((status, line))
    return entries


def unfinished_media_steps(record: "Mapping[str, Any] | None") -> list[str]:
    """The lines of :func:`unfinished_media_entries`: one for each media step *record* shows did not finish cleanly.

    The run index (:mod:`.run_index`) and the SB3 notebook's media repair
    cell read the record through these.
    """
    return [line for _, line in unfinished_media_entries(record)]


def _signal_name(returncode: int) -> str | None:
    if returncode >= 0:
        return None
    try:
        return signal.Signals(-returncode).name
    except ValueError:
        return f"signal {-returncode}"


def _forward_worker_log(text: str, *, failed: bool) -> list[str]:
    """Repeat the child's log through this module's logger at each line's own level; returns its lines."""
    lines = [line for line in (text or "").splitlines() if line.strip()]
    level = logging.INFO
    for line in lines:
        head = line.split(" ", 1)[0]
        level = _WORKER_LEVELS.get(head, level)
        logger.log(logging.DEBUG if failed and level < logging.WARNING else level, "[replay worker] %s", line)
    return lines


#: How long a stalled worker gets to write its stack (replay_worker._guard_child registers SIGUSR1) before the kill.
_STACK_DUMP_WAIT_S = 2.0


def _dump_worker_stack(child: "subprocess.Popen[Any]", *, posix: bool) -> None:
    """Ask a worker taken for hung to write its Python stack into its log, then give it a moment; POSIX only."""
    if not posix or not hasattr(signal, "SIGUSR1"):
        return
    try:
        os.kill(child.pid, signal.SIGUSR1)
    except OSError:
        return
    with contextlib.suppress(subprocess.TimeoutExpired):
        child.wait(timeout=_STACK_DUMP_WAIT_S)


def _log_tail(lines: list[str]) -> list[str]:
    """The worker log's last lines to print, from the start of its last stack dump when it holds one."""
    headers = [index for index, line in enumerate(lines) if "(most recent call first)" in line]
    start = len(lines) - _LOG_TAIL_LINES
    if headers:
        first = headers[-1]
        while first > 0 and (
            "(most recent call first)" in lines[first - 1]
            or lines[first - 1].startswith("  File ")
            or lines[first - 1].strip() == "<no Python frame>"
        ):
            first -= 1
        start = min(start, first)
    return lines[max(0, start) :]


def _kill_worker(child: "subprocess.Popen[Any]", *, posix: bool) -> None:
    """Kill the worker's whole session: mediapy's ffmpeg encoder is the worker's own child."""
    if posix:
        try:
            os.killpg(child.pid, signal.SIGKILL)
            return
        except OSError:
            pass
    child.kill()


def _heartbeat_count(path: Path) -> int | None:
    """The progress count the child last wrote to *path*; ``None`` before the first."""
    record = read_json_object(path)
    beats = record.get("beats") if record is not None else None
    return beats if isinstance(beats, int) else None


def _watch_worker(child: "subprocess.Popen[Any]", heartbeat_path: Path, *, timeout_s: float) -> str:
    """Wait for *child*; ``"exited"``, or ``"stalled"`` once its heartbeat has not moved for *timeout_s*.

    The clock starts when the child does and restarts at each new count, so
    a child is never stopped for being slow, only for making no progress
    (the start, imports and model loads, counts against the first beat).
    """
    interval = max(0.05, min(_WATCH_INTERVAL_S, timeout_s / 10.0))
    last_beats = _heartbeat_count(heartbeat_path)
    last_progress = time.monotonic()
    while True:
        try:
            child.wait(timeout=interval)
            return "exited"
        except subprocess.TimeoutExpired:
            pass
        beats = _heartbeat_count(heartbeat_path)
        now = time.monotonic()
        if beats != last_beats:
            last_beats, last_progress = beats, now
        elif now - last_progress >= timeout_s:
            return "stalled"


def run_replay_worker(request: Mapping[str, Any], *, replays_out: "str | Path", timeout_s: float) -> dict[str, Any]:
    """Record a stage's replays in a child process and copy the finished ones into *replays_out*.

    *request* holds ``_record_stage_replays``' arguments but the species
    configuration and the output directory: ``model_id``, ``env_class``
    (``(module, qualname)``), ``stage_config``, ``stage``, ``algorithm``,
    ``stage_dir``, ``model_dir`` and ``seed``.  It is
    pickled to a private directory; the child
    (:mod:`~environments.shared.reporting.replay_worker`) records into a
    directory of its own and lists each replay's files once the recorder has
    returned for it, so a replay cut short by a crash or the timeout is never
    copied.  The child beats a heartbeat as it renders frames and writes
    files; it is killed when none comes for *timeout_s* (a hang), never for
    the time the whole takes.  Returns the outcome: ``status`` (``done``;
    ``warned``, finished with the recorder's warnings, such as a pair it
    skipped for want of its statistics; ``failed``, including a replay whose
    recording raised; ``timeout`` or ``crashed``), ``returncode`` (and
    ``signal`` for a killed child), ``files`` copied, ``detail``,
    ``elapsed_s``, and the ``warnings`` count with the ``first_warning``.  A plant mismatch in the child
    is raised here as the :class:`~environments.shared.plant_contract.PlantCompatibilityError`
    the in-process recorder raises, after the replays that finished are
    copied.  Whatever the child does raises nothing else; a failure in this
    process (a temporary directory or a copy that fails, a child that cannot
    start) raises as it is, and the caller records it as a failed step.  The
    request carries this process's id and the timeout, so a child whose
    parent dies (a kernel restart) ends itself
    (:mod:`~environments.shared.reporting.replay_worker`).  The child's log
    goes to a file, not a pipe, so a long log never blocks it.
    """
    from ..plant_contract import PlantCompatibilityError

    replays_out = Path(replays_out)
    private = Path(tempfile.mkdtemp(prefix="mesozoic-replay-worker-"))
    try:
        request_path = private / "request.pkl"
        result_path = private / "result.json"
        heartbeat_path = private / "heartbeat.json"
        log_path = private / "worker.log"
        out_dir = private / "out"
        out_dir.mkdir()
        payload = dict(request)
        payload.update(
            output_dir=str(out_dir),
            result_path=str(result_path),
            progress_path=str(private / "progress.json"),
            heartbeat_path=str(heartbeat_path),
            parent_pid=os.getpid(),
            timeout_s=float(timeout_s),
        )
        request_path.write_bytes(pickle.dumps(payload, protocol=pickle.HIGHEST_PROTOCOL))

        env = os.environ.copy()
        # The checkout this process imports, first on the child's path, so the child imports the same code.
        from ..paths import REPOSITORY_ROOT

        root = str(REPOSITORY_ROOT)
        env["PYTHONPATH"] = root + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        env["PYTHONUNBUFFERED"] = "1"
        command = [sys.executable, "-m", REPLAY_WORKER_MODULE, str(request_path)]
        posix = os.name == "posix"
        outcome: dict[str, Any] = {"timeout_s": timeout_s}
        started = time.monotonic()
        with (
            open(log_path, "w", encoding="utf-8", errors="replace") as log_file,
            subprocess.Popen(
                command,
                stdout=log_file,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
                env=env,
                start_new_session=posix,
            ) as child,
        ):
            try:
                if _watch_worker(child, heartbeat_path, timeout_s=timeout_s) == "stalled":
                    _dump_worker_stack(child, posix=posix)
                    _kill_worker(child, posix=posix)
                    child.wait()
                    outcome["status"] = "timeout"
            except BaseException:
                # An interrupt (Ctrl-C, Colab's stop button) reaches this process only: the child runs in a session of
                # its own, so it would render on after the caller has gone.
                _kill_worker(child, posix=posix)
                raise
        outcome["elapsed_s"] = round(time.monotonic() - started, 1)
        log_text = log_path.read_text(encoding="utf-8", errors="replace") if log_path.is_file() else ""
        returncode = child.returncode
        outcome["returncode"] = returncode
        name = _signal_name(returncode)
        if name is not None:
            outcome["signal"] = name

        # The child's record of what finished: read whatever the exit, so a replay that finished before a later
        # one crashed or timed out is kept.  Only names the child listed are copied, and only plain file names.
        result = read_json_object(result_path) or {}
        progress = read_json_object(private / "progress.json") or {}
        copied: list[str] = []
        for entry in progress.get("recorded", []):
            for file_name in entry.get("files", []) if isinstance(entry, dict) else []:
                source = out_dir / str(file_name)
                if Path(str(file_name)).name != str(file_name) or not source.is_file():
                    continue
                atomic_copy(source, replays_out / source.name)
                copied.append(source.name)
        outcome["files"] = sorted(copied)

        worker_status = result.get("status")
        if outcome.get("status") == "timeout":
            outcome["detail"] = (
                f"no frame rendered and no file written for {timeout_s:.0f} s, after {outcome['elapsed_s']:.0f} s in "
                "all; the worker was taken for hung and killed"
            )
        elif returncode < 0:
            outcome["status"] = "crashed"
            outcome["detail"] = f"the worker died of {name} (a native crash, or a kill such as out of memory)"
        elif worker_status == "plant_incompatible":
            outcome["status"] = "failed"
            outcome["detail"] = str(result.get("message") or "plant incompatible")
        elif returncode == 0 and worker_status == "done" and result.get("replay_error"):
            # The recorder caught a replay that raised: one to record again, unlike a pair it skipped.
            outcome["status"] = "failed"
            outcome["detail"] = f"a replay raised {result['replay_error']}"
        elif returncode == 0 and worker_status == "done":
            # The recorder skips a pair it cannot replay (no matched statistics) and logs it: finished, not cleanly,
            # and recording again would skip it again.
            outcome["status"] = "warned" if result.get("warnings") else "done"
        else:
            outcome["status"] = "failed"
            outcome["detail"] = str(result.get("message") or f"the worker exited with code {returncode}")
        for key in ("warnings", "first_warning"):
            if result.get(key):
                outcome[key] = result[key]

        failed = outcome["status"] not in ("done", "warned")
        lines = _forward_worker_log(log_text, failed=failed)
        if failed:
            tail = "\n".join(_log_tail(lines)) or "(the worker wrote nothing)"
            logger.warning(
                "The replay worker for %s did not finish (%s): %s. Replays kept: %s. Last worker output:\n%s",
                request.get("stage_dir"),
                outcome["status"],
                outcome["detail"],
                ", ".join(outcome["files"]) or "none",
                tail,
            )
        if result.get("status") == "plant_incompatible":
            raise PlantCompatibilityError(str(result.get("message")))
        return outcome
    finally:
        shutil.rmtree(private, ignore_errors=True)
