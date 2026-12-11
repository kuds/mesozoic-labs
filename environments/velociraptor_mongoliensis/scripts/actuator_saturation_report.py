"""Report per-actuator force saturation on the anatomical Velociraptor plant.

Thin wrapper kept at this documented path; the measurement now lives in
``environments/shared/scripts/actuator_saturation_report.py`` so every
species runs the identical excitation (docs/investigations/
STAGE2_RECOMMENDATIONS.md). Extra CLI args are forwarded, so this also
accepts the shared script's arguments, e.g. a cadence override,
``--model-id velociraptor_mongoliensis anatomical --hz 1.5``.

Usage::

    python environments/velociraptor_mongoliensis/scripts/actuator_saturation_report.py
"""

import sys
from pathlib import Path

# Add repo root to path
_repo_root = str(Path(__file__).resolve().parents[3])
if _repo_root not in sys.path:
    sys.path.insert(0, _repo_root)

from environments.shared.scripts.actuator_saturation_report import main

_DEFAULT_MODEL_ARGS = ["--model-id", "velociraptor_mongoliensis", "anatomical"]


def _argv_with_default_model(argv: list[str]) -> list[str]:
    if any(arg in ("-h", "--help", "--model-id") or arg.startswith("--model-id=") for arg in argv):
        return argv
    return [*_DEFAULT_MODEL_ARGS, *argv]


if __name__ == "__main__":
    main(_argv_with_default_model(sys.argv[1:]))
