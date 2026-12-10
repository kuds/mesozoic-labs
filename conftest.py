import os
import sys
from pathlib import Path

# Add repo root so package imports like `from environments.…` work
# even when running pytest without `pip install -e .`
_repo_root = str(Path(__file__).resolve().parent)
if _repo_root not in sys.path:
    sys.path.insert(0, _repo_root)

# Replays render in-process under test: the tests patch ``record_stage_video``
# in this process, which a replay child process would not see.  The child is
# tested on its own (``test_replay_isolation.py``), passing the mode explicitly.
os.environ.setdefault("MESOZOIC_REPLAY_ISOLATION", "inline")
