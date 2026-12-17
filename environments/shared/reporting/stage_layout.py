"""Where a stage's generated artifacts live.

One module owns the stage-directory layout so writers and readers cannot
drift apart.  Before this existed the figures, the replay videos, and the
per-frame stance CSVs were written straight into the stage root by three
unrelated call sites, and the only reader (the GCS upload, retired by D-D17)
found them with a hand-written ``glob("*.mp4")`` — a pairing that breaks
silently the moment either side moves.

The layout
----------
New runs keep renderable outputs in ``reports/<stage>/``. Standalone stages
and older runs keep the same files directly in the stage. The run's
provenance selects the layout, even before the first render::

    reports/NN_<stage_id>/  (01_hold/, 03_locomote/, ...)
    ├── figures/    training_curves.png  foot_contacts.png  stance_diagnostics.png
    │   │           locomotion_health.png  behavioral_metrics.png  gate_progress.png
    │   │           command_tracking.png  command_gate_progress.png  (command_tracking/v1 only)
    │   └── training_history/  01_outcomes.png ... 12_hip_roll.png  13_commands.png ... 20_gait_ledger.png
    │                          training_history.html  training_history.json
    ├── replays/    <species>_<embodiment>_<algo>_stage<N>_<label>.mp4  (+ _front/_side views)
    │               <species>_<embodiment>_<algo>_stage<N>_<label>_stance.csv
    └── media_status.json  (the figure and replay steps' record, media_runtime.MediaStatus)

``figures/training_history/`` holds the training-history report
(:mod:`~environments.shared.reporting.training_history`) that
``generate_stage_artifacts`` draws from the stage's ledgers at stage end: a
page set, the HTML page embedding it and its JSON summary, in a directory of
their own so the per-stage figures above stay one flat list.

Only the *generated* artifacts move.  ``evaluations.npz``, ``diagnostics.npz``
and ``evaluation_{selected,final}.csv`` deliberately stay in the stage root:
the first two are written during training by SB3 callbacks on the hot path
and are read by a dozen call sites, and the
evaluation CSVs are the publication evidence contract that
``result_bundle.audit`` names by fixed relative path.  Moving those is a
larger change with a different risk profile and is not what this module is
for.

Filenames inside ``replays/`` are unchanged by the move.  They still carry
the redundant ``<species>_<embodiment>_<algo>_stage<N>`` prefix that the
path already states (the model is two parts since decision D-D33); dropping
it is a separate rename, and doing both at once would make a mechanical move
indistinguishable from a semantic one in review.

Reading old runs
----------------
:func:`iter_replay_files` falls back to the legacy flat location, so a
stage written before ``replays/`` existed keeps resolving.  New runs write
only the nested form; nothing rewrites history.
"""

from __future__ import annotations

import logging
import shutil
import tempfile
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator

from ..run_layout import FIGURES_DIRNAME, REPLAYS_DIRNAME, TRAINING_HISTORY_DIRNAME, RunLayout, report_directory

logger = logging.getLogger(__name__)

#: Suffixes that belong under ``replays/``.  The stance CSV is a per-frame
#: trace of the very episode the video shows, so it travels with it rather
#: than with the evaluation evidence.
_REPLAY_SUFFIXES: tuple[str, ...] = (".mp4", ".csv")


def reports_dir(stage_dir: "str | Path") -> Path:
    """The output root for this stage's media, selected by the run's layout."""
    stage = Path(stage_dir)
    if not stage.name or stage.name == "..":
        stage = stage.resolve()
    return RunLayout.for_stage(stage).stage_reports(stage)


def _directory(parent: Path, name: str, *, create: bool) -> Path:
    path = report_directory(parent, name)
    if create:
        path.mkdir(parents=True, exist_ok=True)
    return path


def figures_dir(stage_dir: "str | Path", *, create: bool = False) -> Path:
    """Return the directory generated plots are written to."""
    return _directory(reports_dir(stage_dir), FIGURES_DIRNAME, create=create)


def training_history_dir(stage_dir: "str | Path", *, create: bool = False) -> Path:
    """Return the directory the stage-end training-history report is written to (inside :func:`figures_dir`)."""
    return _directory(figures_dir(stage_dir), TRAINING_HISTORY_DIRNAME, create=create)


def replays_dir(stage_dir: "str | Path", *, create: bool = False) -> Path:
    """Return the directory replay videos and stance CSVs are written to."""
    return _directory(reports_dir(stage_dir), REPLAYS_DIRNAME, create=create)


def iter_replay_files(stage_dir: "str | Path") -> Iterator[Path]:
    """Yield every replay video and stance CSV, nested or legacy.

    Legacy stage roots hold the videos beside ``evaluation_*.csv`` and
    ``stage_config.json``, so the flat branch matches ``*.mp4`` plus only
    those CSVs whose name ends in ``_stance`` — matching every CSV there
    would sweep up the publication evidence files.
    """
    yield from iter_replay_files_in(reports_dir(stage_dir))


def iter_replay_files_in(stage_path: Path) -> Iterator[Path]:
    """List replays in an already resolved stage report directory."""
    seen: set[str] = set()
    nested = report_directory(stage_path, REPLAYS_DIRNAME)
    if nested.is_dir():
        for path in sorted(nested.iterdir()):
            if path.is_file() and path.suffix in _REPLAY_SUFFIXES:
                seen.add(path.name)
                yield path
    # `is_file()` on the legacy branch too: the nested branch guards it, and an
    # accessor that yields a directory for one layout but not the other hands
    # its caller -- ``notebook_runtime.display_stage_videos`` -- something it cannot read.
    for pattern in ("*.mp4", "*_stance.csv"):
        for path in sorted(stage_path.glob(pattern)):
            if path.name not in seen and path.is_file():
                yield path


def iter_figure_files_in(directory: Path) -> Iterator[Path]:
    """List figures and training-history files in an already resolved stage report directory."""
    figures = report_directory(directory, FIGURES_DIRNAME)
    yield from (path for path in figures.rglob("*") if path.is_file())
    yield from (path for path in directory.glob("*.png") if path.is_file())


@dataclass
class Publication:
    """Files copied to the report directory and any failures from this attempt."""

    files: list[str] = field(default_factory=list)
    failed: list[str] = field(default_factory=list)


@contextmanager
def staged_artifacts(
    stage_dir: "str | Path", *, enabled: bool = True, publication: Publication | None = None
) -> Iterator[Path]:
    """Render generated artifacts locally, then publish them in one pass.

    Yields a directory to write into that mirrors the stage layout.  On
    exit every file below it is copied into :func:`reports_dir` at the same
    relative path, via :func:`~environments.shared.file_io.atomic_copy`.
    The optional *publication* records what reached the destination.

    Why this exists: a stage directory is normally a Drive or GCS-FUSE
    mount, and both matplotlib's ``savefig`` and mediapy's encoder write
    incrementally.  Each flush of a 700 KB mp4 or a 300 KB png is a
    separate round trip to remote storage, interleaved with the encode
    itself.  Rendering to local scratch turns that into one sequential
    copy per file, and means a runtime that dies mid-encode leaves the
    stage directory holding the previous complete artifact set rather
    than a half-written video.

    Sized on run ``20260801_021545`` stage 1 — the 13 generated artifacts
    there total 8.15 MB, which at a 64 KB flush is **130 writes against
    the mount, reduced to 13**.  The absolute time saved is modest (a
    fraction of a second at a plausible per-flush latency); the durability
    and the untouched mount during encode are the point.  The dominant
    Drive cost in a stage directory remains the ~30 model and vecnorm
    files under ``models/``, which this does not address.

    Publication happens in a ``finally``, so the artifacts that *did*
    render still land when a later one raises.  That matters because
    ``generate_stage_artifacts`` records the best and final replays in
    sequence: a plant-identity mismatch on the second must not discard
    the first.

    Pass ``enabled=False`` to write straight through to the report directory —
    used by callers that are already writing to local disk, where the
    staging copy is pure overhead.
    """
    destination = reports_dir(stage_dir)
    if not enabled:
        destination.mkdir(parents=True, exist_ok=True)
        yield destination
        return

    staging = Path(tempfile.mkdtemp(prefix="mesozoic-stage-artifacts-"))
    try:
        yield staging
    finally:
        try:
            # A long render may outlive a mount change. Recheck both the
            # layout and the report directory before publishing anything.
            if reports_dir(stage_dir) != destination:
                raise ValueError(f"Report layout changed during rendering for {stage_dir}")
            published, total_bytes = publish_tree(staging, destination, publication=publication)
            if published:
                logger.info(
                    "Published %d generated artifact(s) (%.1f MB) to %s",
                    published,
                    total_bytes / 1e6,
                    destination,
                )
        except Exception as exc:
            if publication is not None:
                publication.failed.append(f"{type(exc).__name__}: {exc}")
            logger.warning("Publishing staged artifacts to %s failed", destination, exc_info=True)
        finally:
            shutil.rmtree(staging, ignore_errors=True)


def publish_tree(
    source: "str | Path", destination: "str | Path", *, publication: Publication | None = None
) -> tuple[int, int]:
    """Atomically copy every file under *source* into *destination*.

    Relative paths are preserved, so ``source/figures/x.png`` lands at
    ``destination/figures/x.png``.  Returns ``(file_count, total_bytes)``.

    A file that fails to copy is logged and skipped rather than aborting
    the rest: these are diagnostics, and losing one plot must not cost a
    completed run the other twelve artifacts.
    """
    from ..file_io import atomic_copy

    source_path = Path(source)
    destination_path = Path(destination)
    published = 0
    total_bytes = 0
    if not source_path.is_dir():
        return 0, 0

    for path in sorted(source_path.rglob("*")):
        if not path.is_file():
            continue
        relative = path.relative_to(source_path)
        try:
            # A pre-existing subdirectory symlink could redirect repair into sealed evidence.
            parent = destination_path
            for name in relative.parts[:-1]:
                parent = report_directory(parent, name)
            size = path.stat().st_size
            atomic_copy(path, parent / path.name)
        except Exception:
            if publication is not None:
                publication.failed.append(relative.as_posix())
            logger.warning("Could not publish staged artifact %s", relative, exc_info=True)
            continue
        if publication is not None:
            publication.files.append(relative.as_posix())
        published += 1
        total_bytes += size
    return published, total_bytes
