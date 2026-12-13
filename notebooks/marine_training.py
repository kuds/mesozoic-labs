"""Support the optional swimmer screen in sb3_training.ipynb, including a sparse Colab checkout."""

import os
import signal
import subprocess
import sys
import tempfile
from pathlib import Path

from environments.shared.file_io import read_json_object


def ensure_sources(root: Path, *, in_colab: bool, species: str) -> None:
    """Expand only a sparse Colab checkout. Never replace its cone or switch revisions."""
    swimmer = "examples/nanaimoteuthis_haggarti"
    shared = "examples/shared"
    if species not in ("nanaimoteuthis_haggarti", "keuppia_levante"):
        raise ValueError(f"Unknown marine species: {species}")
    folders = [swimmer, shared]
    required = [root / swimmer / "model.xml", root / shared / "train_marine.py", root / shared / "still_seawater.xml"]
    if species == "keuppia_levante":
        folders.append("examples/keuppia_levante")
        required.extend(root / folders[-1] / name for name in ("swim.py", "model.xml"))
    if in_colab and not all(path.is_file() for path in required):
        sparse = subprocess.run(
            ["git", "config", "--bool", "--get", "core.sparseCheckout"], cwd=root, capture_output=True, text=True
        )
        if sparse.stdout.strip() == "true":
            subprocess.run(["git", "sparse-checkout", "add", *folders], cwd=root, check=True)
    if missing := [str(path) for path in required if not path.is_file()]:
        raise RuntimeError(f"Missing swimmer files {missing}. Check the checkout and REPO_REF, then rerun setup.")


def run_swimming(root: Path, output: Path, args: list[str]) -> None:
    """Use the kernel's interpreter, with fresh BLAS settings and importable worker functions."""
    command = [
        sys.executable,
        "-m",
        "examples.shared.train_marine",
        "--output",
        str(output),
        *args,
    ]
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MPLBACKEND="Agg")
    print(f"Marine training results and checkpoints: {output}", flush=True)
    # Keep verbose CLI JSON and tracebacks off the notebook until needed. Poll the
    # compact progress file, never a growing log or a partially written checkpoint.
    last = None
    with (
        tempfile.TemporaryFile() as log,
        subprocess.Popen(
            command, cwd=root, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=os.name == "posix"
        ) as proc,
    ):
        try:
            while proc.poll() is None:
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    row = read_json_object(output / "progress.json")
                    if row and row != last:
                        last = row
                        print(
                            f"{row['state']} · {row['total_decisions']:,} / {row['target_decisions']:,} decisions"
                            f" · latest checkpoint: {row['latest_checkpoint'] or 'none yet'}",
                            flush=True,
                        )
        except BaseException:
            # A notebook interrupt must stop parallel evaluation workers as well.
            if proc.poll() is None:
                if os.name == "posix":
                    os.killpg(proc.pid, signal.SIGTERM)
                else:
                    proc.terminate()
            raise
        if proc.returncode:
            log.seek(0)
            raise RuntimeError(f"Marine training exited with {proc.returncode}.\n{log.read().decode(errors='replace')}")
    print(f"Screen complete. Reports saved in {output / 'reports'}")
