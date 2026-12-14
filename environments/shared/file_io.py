"""Streaming file hashes and atomic file-write helpers for training artifacts.

Training artifacts frequently live on FUSE-mounted remote storage
(Google Drive on Colab, or a ``/gcs/`` FUSE mount). An in-place streaming write
there can be observed — or permanently left — truncated if the runtime
dies mid-flush; ``np.savez`` in particular rewrites the whole zip on
every call, so the file spends real time in a half-written state.
These helpers stage writes locally and publish with copy-to-temp +
``os.replace`` so the destination path always holds a complete file.

:func:`read_json_object` is the shared lenient reader of the JSON records
they write: a record that is missing, unreadable or not an object reads as
``None``.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import shutil
import sys
import tempfile
import threading
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

_UMASK_LOCK = threading.Lock()


def sha256_hex(path: str | Path) -> str:
    """Hash file bytes without loading an entire checkpoint or video into memory."""
    with Path(path).open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def sha256_file(path: str | Path) -> str:
    """Return the portable digest stored in result bundles and checkpoint records."""
    return "sha256:" + sha256_hex(path)


def _current_umask() -> int:
    """Return the process's current umask without racing concurrent threads.

    On Linux, ``/proc/self/status`` exposes the process umask read-only
    (``Umask:``), so callers never clear the process-global mask even briefly
    while still reflecting runtime ``os.umask`` changes.  Elsewhere, serialize
    the unavoidable set-and-restore with a module lock.
    """
    if sys.platform.startswith("linux"):
        try:
            with open("/proc/self/status", encoding="ascii", errors="ignore") as status:
                for line in status:
                    if line.startswith("Umask:"):
                        return int(line.split(":", 1)[1].strip(), 8)
        except (OSError, ValueError):
            pass
    with _UMASK_LOCK:
        mask = os.umask(0)
        os.umask(mask)
    return mask


def default_file_mode() -> int:
    """The mode a plain ``open(..., "w")`` creates a file with under the current umask.

    ``mkstemp`` creates its temporary 0600 regardless of the umask, so a file
    published from one with ``os.replace`` would otherwise land owner-only
    beside the 0644 files ``Path.write_text`` and ``result_bundle.hashing``
    write next to it -- a bundle whose ``summary.json`` a second account or
    a group share cannot read.
    """
    return 0o666 & ~_current_umask()


#: Backwards-compatible private alias kept for existing callers/tests.
_default_file_mode = default_file_mode


def default_dir_mode() -> int:
    """The mode a plain ``mkdir`` creates a directory with under the current umask (``mkdtemp`` makes 0700)."""
    return 0o777 & ~_current_umask()


def atomic_copy(src: "str | Path", dst: "str | Path", *, temp_prefix: str | None = None) -> None:
    """Copy *src* over *dst* without exposing a partially-written file.

    The bytes are first copied to a temp file in *dst*'s directory, then
    moved into place with ``os.replace`` so readers (and a runtime
    teardown) only ever see either the old complete file or the new one.
    The temp file is named ``<temp_prefix><random>.tmp``; *temp_prefix*
    defaults to ``.<dst name>.``.  It should start with a dot, so an unfinished
    copy prevents bundle finalization.  The TensorBoard
    sync passes one without ``tfevents``, which TensorBoard would read as an
    event file (:mod:`~environments.shared.tb_sync`).
    """
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    prefix = f".{dst.name}." if temp_prefix is None else temp_prefix
    fd, tmp = tempfile.mkstemp(prefix=prefix, suffix=".tmp", dir=str(dst.parent))
    os.close(fd)
    try:
        shutil.copyfile(str(src), tmp)
        os.chmod(tmp, default_file_mode())
        os.replace(tmp, str(dst))
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def atomic_write_bytes(path: "str | Path", data: bytes) -> None:
    """Write raw *data* to *path* through a hidden temp file and ``os.replace``."""
    atomic_write_chunks(path, (data,))


def atomic_write_chunks(path: "str | Path", chunks: Iterable[bytes]) -> None:
    """Atomically publish a binary stream without materializing the whole file."""
    dst = Path(path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{dst.name}.", suffix=".tmp", dir=str(dst.parent))
    try:
        try:
            handle = os.fdopen(fd, "wb")
        except BaseException:
            os.close(fd)
            raise
        with handle:
            handle.writelines(chunks)
            if hasattr(os, "fchmod"):
                os.fchmod(handle.fileno(), default_file_mode())
        if not hasattr(os, "fchmod"):
            os.chmod(tmp, default_file_mode())
        os.replace(tmp, str(dst))
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def atomic_write_text(path: "str | Path", text: str, *, encoding: str = "utf-8", newline: str | None = None) -> None:
    """Write *text* to *path* without exposing a partially-written file.

    Staged to a temp file in *path*'s directory and published with
    ``os.replace``, so a runtime killed mid-write leaves the previous file
    (or no file) rather than a truncated one -- a half-written JSON record
    on a FUSE mount otherwise wedges every later reader with a decode error.
    *newline* is ``open``'s: ``""`` writes line endings untranslated (the
    ``csv`` module's ``\\r\\n``).  The temp file's name starts with a dot and
    ends in ``.tmp``, so unfinished writes can be detected before
    the bundle is finalized.
    """
    dst = Path(path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{dst.name}.", suffix=".tmp", dir=str(dst.parent))
    try:
        try:
            handle = os.fdopen(fd, "w", encoding=encoding, newline=newline)
        except BaseException:
            os.close(fd)
            raise
        with handle:
            handle.write(text)
            if hasattr(os, "fchmod"):
                os.fchmod(handle.fileno(), default_file_mode())
        if not hasattr(os, "fchmod"):
            os.chmod(tmp, default_file_mode())
        os.replace(tmp, str(dst))
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def atomic_write_json(
    path: "str | Path",
    value: Any,
    *,
    indent: int | None = 2,
    sort_keys: bool = False,
    ensure_ascii: bool = True,
    allow_nan: bool = True,
    default: Callable[[Any], Any] | None = None,
    trailing_newline: bool = True,
    encoding: str = "utf-8",
) -> Path:
    """``json.dumps(value, ...)`` written to *path* atomically; returns *path*.

    The keyword arguments are ``json.dumps``'s, so a writer that switches to
    this keeps its exact bytes by passing the arguments it used before, plus
    ``trailing_newline=False`` where it wrote none.  The value is serialized
    before anything is opened, so a serialization error (``allow_nan=False``
    meeting a NaN, an unserializable value) leaves the previous file intact.
    """
    text = json.dumps(
        value,
        indent=indent,
        sort_keys=sort_keys,
        ensure_ascii=ensure_ascii,
        allow_nan=allow_nan,
        default=default,
    )
    atomic_write_text(path, text + "\n" if trailing_newline else text, encoding=encoding)
    return Path(path)


def read_json_object(path: "str | Path") -> dict[str, Any] | None:
    """The JSON object *path* holds, or ``None``.

    The shared lenient reader: ``None`` when the file is absent (or a
    directory), unreadable, not UTF-8, not JSON (a byte-order mark included)
    or JSON that is not an object -- every case a record that proves nothing.
    NaN and infinities are accepted, as :func:`atomic_write_json` writes them.
    A reader that must refuse a bad record reads the file itself and says why.
    """
    try:
        value = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return value if isinstance(value, dict) else None


def atomic_write_csv(
    path: "str | Path",
    fieldnames: Sequence[str],
    rows: Iterable[Mapping[str, Any]],
    *,
    encoding: str = "utf-8",
) -> Path:
    """A ``csv.DictWriter`` table (header, then *rows*) written to *path* atomically; returns *path*.

    The bytes are those of a ``DictWriter`` in the default ``excel`` dialect
    writing to a file opened with ``newline=""`` (``\\r\\n`` row endings).
    Every row is rendered before anything is opened, so a row with a key
    outside *fieldnames* raises ``ValueError`` and leaves the previous file
    intact.
    """
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=list(fieldnames))
    writer.writeheader()
    writer.writerows(rows)
    atomic_write_text(path, buffer.getvalue(), encoding=encoding, newline="")
    return Path(path)


def atomic_savez(path: "str | Path", **arrays) -> None:
    """``np.savez`` to *path* atomically.

    The archive is written to local scratch first (fast, reliable local
    disk), then published to *path* via :func:`atomic_copy`.
    """
    import numpy as np

    fd, tmp_local = tempfile.mkstemp(suffix=".npz")
    os.close(fd)
    try:
        np.savez(tmp_local, **arrays)
        atomic_copy(tmp_local, path)
    finally:
        try:
            os.unlink(tmp_local)
        except OSError:
            pass
