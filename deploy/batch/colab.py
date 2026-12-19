"""Export selected Colab runs from mounted My Drive for Google Picker."""

import argparse
import shutil
import stat
from pathlib import Path
from zipfile import ZIP_STORED, BadZipFile, ZipFile

from environments.shared.file_io import sha256_hex
from environments.shared.result_bundle import (
    load_provenance,
    refuse_output_inside_run,
    verify_artifact_manifest,
)
from environments.shared.result_bundle.naming import sb3_output_identity
from environments.shared.run_layout import RunLayout
from environments.shared.run_tree import CERTIFY, run_placement_error

from .recipe import MAX_ARCHIVE_BYTES, destination, valid_run_name


def _check_identity(run, target):
    """Compare the sealed identity with the original or intended notebook path."""
    record = load_provenance(run)
    if not target.parent.match(destination(record.get("species"), CERTIFY)):
        raise ValueError("Select an anatomical PPO certification run")
    if problem := run_placement_error(target, provenance=record):
        raise ValueError(problem)
    algorithm, _ = sb3_output_identity(record.get("algorithm"), record.get("backend"))
    if algorithm != "PPO" or record.get("run_id") != target.name:
        raise ValueError("Colab provenance does not match the selected run")


def export_run(run: Path, output_dir: Path) -> Path:
    """Package only sealed evidence. Leave the source and any previous export untouched."""
    run = run.resolve()
    refuse_output_inside_run(output_dir, protected_dirs=(run.parent,))
    manifest = verify_artifact_manifest(run)
    if not valid_run_name(run.name) or manifest["run_id"] != run.name:
        raise ValueError("Expected the original Colab run ID as the folder name")
    _check_identity(run, run)
    paths = [run / entry["path"] for entry in manifest["files"]]
    paths.append(RunLayout(run).manifest_path)
    if any(path.resolve() != path for path in paths):
        raise ValueError("Cannot export linked files")
    if sum(path.stat().st_size for path in paths) > MAX_ARCHIVE_BYTES:
        raise ValueError("Colab export exceeds the archive size limit")

    output_dir.mkdir(exist_ok=True, parents=True)
    output = output_dir / f"{run.name}.zip"
    with output.open("xb") as stream:
        try:
            with ZipFile(stream, "w", strict_timestamps=False) as archive:
                for path in paths:
                    archive.write(path, path.relative_to(run))
            if stream.tell() > MAX_ARCHIVE_BYTES:
                raise ValueError("Colab export exceeds the archive size limit")
        except BaseException:
            output.unlink(missing_ok=True)
            raise
    return output


def unpack_run(path, digest, run, target, *, include=None):
    """Unpack a pinned export in a fresh temporary directory before the shared manifest audit."""
    if path.stat().st_size > MAX_ARCHIVE_BYTES or sha256_hex(path) != digest:
        raise ValueError("Colab export failed checksum verification")
    try:
        with ZipFile(path) as archive:
            names = set()
            remaining = MAX_ARCHIVE_BYTES
            for item in archive.infolist():
                name = item.filename
                relative = Path(name)
                remaining -= item.file_size
                if (
                    name != item.orig_filename
                    or not relative.parts
                    or relative.is_absolute()
                    or name != relative.as_posix()
                    or ".." in relative.parts
                    or "\\" in name
                    or name in names
                    or not stat.S_ISREG(item.external_attr >> 16)
                    or item.compress_type != ZIP_STORED
                    or item.file_size != item.compress_size
                    or item.flag_bits & 1
                    or remaining < 0
                ):
                    raise ValueError("Invalid Colab export member")
                names.add(name)
                if include is not None and not include(relative):
                    continue
                dest = run / relative
                dest.parent.mkdir(exist_ok=True, parents=True)
                with archive.open(item) as source, dest.open("xb") as output:
                    shutil.copyfileobj(source, output)
    except (BadZipFile, EOFError, NotImplementedError, FileExistsError, NotADirectoryError) as exc:
        raise ValueError("Invalid Colab export") from exc
    _check_identity(run, target)
    return names


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="+", help="Original anatomical/ppo/<run_id> directories")
    parser.add_argument("--output-dir", type=Path, required=True, help="Private My Drive folder outside logs")
    args = parser.parse_args()
    for run in args.runs:
        run = run.resolve()
        path = export_run(run, args.output_dir)
        print(f"Select {path.name} with --colab-run {run.parents[2].name}/{run.name}")


if __name__ == "__main__":
    main()
