"""The repository root every repository-relative path derives from.

The one place it is computed from ``__file__``; a module that needs the root
imports :data:`REPOSITORY_ROOT` from here.  ``test_repository_root.py``
refuses a second computation, with two listed exceptions: the scripts'
``sys.path`` bootstraps (they run before ``environments`` is importable) and
five older anchors of the ``configs`` directory kept under their own names
(two of them, ``stage_manifest._CONFIGS_DIR`` and
``recovery_calibration.CONFIGS_ROOT``, are patched by tests).

``plant_contract.constants`` rebinds the root as its own attribute and stays
the patch point for the plant contract: its consumers read
``constants.REPOSITORY_ROOT`` at call time, and ``behavior_env.py``
imports it as ``plant_contract.REPOSITORY_ROOT``.  The value enters the
repository-relative paths the plant source closure hashes, so it must not
change.

Expressed via a named anchor (``environments/shared``, this module's own
directory) rather than a bare ``parents[N]`` count, because a raw count
silently changes meaning when a module moves to a different depth and stays
byte-identical while doing so.  ``test_repository_root_resolves_to_the_repository``
pins the result.  Standard library only, so any module may import it.
"""

from __future__ import annotations

import os
from pathlib import Path

#: ``environments/shared``, this module's directory.
SHARED_ROOT = Path(__file__).resolve().parent
#: The ``environments`` package: ``environments/shared`` one level up.  Each
#: model's MJCF is built from it (``ModelId.asset_path``; decision D-D33).
ENVIRONMENTS_ROOT = SHARED_ROOT.parent
#: Root of the checkout or installed packages, including the model assets and configs.
REPOSITORY_ROOT = SHARED_ROOT.parents[1]


def training_logs_root() -> Path:
    """Keep logs in the checkout for source installs and in the invocation directory for wheels.

    ``MESOZOIC_LOGS_ROOT`` gives a training process a tree of its own, so runs side by side on one
    machine never see each other's unfinished files.
    """
    if override := os.environ.get("MESOZOIC_LOGS_ROOT"):
        return Path(override).absolute()
    # The project file accompanies a checkout (including editable installs) and is absent from the wheel.
    # A wheel's package directory may be read-only, and the caller may change directories after import.
    root = REPOSITORY_ROOT if (REPOSITORY_ROOT / "pyproject.toml").is_file() else Path.cwd()
    return root / "logs"
