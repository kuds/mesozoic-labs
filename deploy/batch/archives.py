"""Read a verified object into a fresh directory without trusting ZIP member paths."""

import shutil
import stat
import zlib
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZIP_STORED, BadZipFile, ZipFile

from environments.shared.result_bundle import load_provenance
from environments.shared.result_bundle.naming import sb3_output_identity
from environments.shared.run_tree import CERTIFY, run_placement_error, tree_kind

from .recipe import MAX_ARCHIVE_BYTES, destination


def check_identity(run, target, *, colab=False):
    """Compare the sealed identity with the original or intended notebook path."""
    record = load_provenance(run)
    if not target.parent.match(destination(record.get("species"), CERTIFY if colab else tree_kind(target))):
        raise ValueError("Unexpected species or anatomical PPO run tree")
    if problem := run_placement_error(target, provenance=record):
        raise ValueError(problem)
    algorithm, _ = sb3_output_identity(record.get("algorithm"), record.get("backend"))
    if algorithm != "PPO" or record.get("run_id") != target.name:
        raise ValueError("Archive provenance does not match the selected run")


def relative_path(name):
    relative = Path(name)
    if (
        not relative.parts
        or relative.is_absolute()
        or name != relative.as_posix()
        or ".." in relative.parts
        or "\\" in name
        or "\0" in name
    ):
        raise ValueError("Invalid training archive member path")
    return relative


def unpack_run(path, run, *, colab=False, include=None):
    """Colab exports are stored verbatim. Batch archives may also use deflate."""
    if path.stat().st_size > MAX_ARCHIVE_BYTES:
        raise ValueError("Training archive exceeds the size limit")
    allowed = (ZIP_STORED,) if colab else (ZIP_STORED, ZIP_DEFLATED)
    try:
        with ZipFile(path) as archive:
            names = set()
            remaining = MAX_ARCHIVE_BYTES
            for item in archive.infolist():
                name = item.filename
                relative = relative_path(name)
                remaining -= item.file_size
                if (
                    name != item.orig_filename
                    or name in names
                    or not stat.S_ISREG(item.external_attr >> 16)
                    or item.compress_type not in allowed
                    or (item.compress_type == ZIP_STORED and item.file_size != item.compress_size)
                    or item.flag_bits & 1
                    or remaining < 0
                ):
                    raise ValueError("Invalid training archive member")
                names.add(name)
                if include is not None and not include(relative):
                    continue
                dest = run / relative
                dest.parent.mkdir(exist_ok=True, parents=True)
                with archive.open(item) as source, dest.open("xb") as output:
                    shutil.copyfileobj(source, output)
    except (BadZipFile, zlib.error, EOFError, NotImplementedError, FileExistsError, NotADirectoryError) as exc:
        raise ValueError("Invalid training archive") from exc
    return names, archive.comment
