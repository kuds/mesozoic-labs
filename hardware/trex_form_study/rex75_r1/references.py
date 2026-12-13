"""Regenerate the five R1 trajectories from the archived study, without editing it.

Set STUDY to the archived hardware/trex_form_study directory (commit
082555fa9922b3d5883be4af30dfded72e8d4fdb). REGEN overrides the output
directory, which defaults to input/ alongside this script.
"""

import hashlib
import json
import multiprocessing
import os
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.dont_write_bytecode = True
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
os.environ["MUJOCO_GL"] = "disable"
for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

BODY = "75-M-H-10"
GAITS = ("nominal", "brisk")
SWITCHES = ("nominal_to_brisk", "start", "stop")


def generate(job):
    study, scratch, name = job
    sys.path.insert(0, str(study))
    from designlab.stage1 import refs, transitions

    print(f"Generating {name}", flush=True)
    # refs.source reconstructs full-precision geometry in a temporary directory
    # and verifies its XML. No prebuilt stage1/models or provenance writes.
    if name in GAITS:
        refs.gait.set_accuracy(refs.ACCURACY)
        source = refs.source(BODY)
        refs.write(source, refs.generate(source, name), scratch / "refs")
    else:
        transitions._job(dict(body=BODY, name=name, out=str(scratch)))
    print(f"Generated {name}", flush=True)


def main():
    if not os.getenv("STUDY"):
        raise SystemExit("Set STUDY to the archived hardware/trex_form_study directory")
    study = Path(os.environ["STUDY"]).expanduser().resolve()
    records = study / "stage1/runs/2026-11-08" / BODY
    dest = Path(os.getenv("REGEN") or Path(__file__).resolve().parent / "input").expanduser().resolve() / BODY
    expected = {}
    for document, group, names in (("refs.json", "references", GAITS), ("transitions.json", "transitions", SWITCHES)):
        table = json.loads((records / document).read_text())[group]
        for name in names:
            item = table[name]
            expected[item["file"]] = item["sha256"]

    dest.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest) as temp:
        scratch = Path(temp)
        # Complete both periodic gaits before the transitions load them.
        with ProcessPoolExecutor(max_workers=3, mp_context=multiprocessing.get_context("spawn")) as pool:
            for names in (GAITS, SWITCHES):
                list(pool.map(generate, [(study, scratch, name) for name in names]))
        for path, digest in expected.items():
            actual = hashlib.sha256((scratch / path).read_bytes()).hexdigest()
            if actual != digest:
                raise SystemExit(f"{path}: expected {digest}, got {actual}. No trajectories installed.")
            print(f"Verified {path} {digest}", flush=True)
        for path in expected:
            (dest / path).parent.mkdir(exist_ok=True, parents=True)
            (scratch / path).replace(dest / path)
    print(f"Installed {len(expected)} verified trajectories under {dest}")


if __name__ == "__main__":
    main()
