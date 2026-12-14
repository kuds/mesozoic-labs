"""Import-time compatibility for SB3 training and replay processes."""

import os
import sys
from types import ModuleType


def configure_tensorboard() -> None:
    """Keep TensorBoard logging available without loading TensorFlow alongside OSMesa.

    PyOpenGL loads OSMesa's LLVM globally. Importing SB3 then imports
    torch.utils.tensorboard, which can load a second LLVM via TensorFlow
    and abort the process. TensorBoard's no_tensorflow build uses this
    marker to select its bundled filesystem and event-writing support.
    Each fresh Python process needs it before its first SB3 import.
    """
    if os.environ.get("MUJOCO_GL") == "osmesa":
        name = "tensorboard.compat.notf"
        sys.modules.setdefault(name, ModuleType(name))
