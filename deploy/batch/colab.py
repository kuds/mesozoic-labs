"""Export selected training runs for Batch using Cloud Storage or Drive."""

import argparse
from pathlib import Path
from zipfile import ZipFile

from environments.shared.result_bundle import (
    refuse_output_inside_run,
    verify_artifact_manifest,
)
from environments.shared.run_layout import RunLayout

from .archives import check_identity
from .recipe import MAX_ARCHIVE_BYTES, valid_run_name


def export_run(run: Path, output_dir: Path) -> Path:
    """Package only sealed evidence. Leave the source and any previous export untouched."""
    run = run.resolve()
    refuse_output_inside_run(output_dir, protected_dirs=(run.parent,))
    manifest = verify_artifact_manifest(run)
    if not valid_run_name(run.name) or manifest["run_id"] != run.name:
        raise ValueError("Expected the original Colab run ID as the folder name")
    check_identity(run, run, colab=True)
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="+", help="Original anatomical/ppo/<run_id> directories")
    parser.add_argument("--output-dir", type=Path, required=True, help="Private directory outside logs")
    args = parser.parse_args()
    for run in args.runs:
        run = run.resolve()
        path = export_run(run, args.output_dir)
        print(f"Created {path}. For Drive, use --colab-run {run.parents[2].name}/{run.name}")


if __name__ == "__main__":
    main()
