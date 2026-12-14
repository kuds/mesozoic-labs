"""Resolve package exports on demand without importing optional backends on startup."""

from importlib import import_module
from typing import Any


def resolve_export(namespace: dict[str, Any], modules: dict[str, tuple[str, ...]], name: str) -> Any:
    """Import a named submodule or cache one of its exports in the calling package."""
    package = namespace["__name__"]
    if name in modules:
        return import_module(f".{name}", package)
    for module, exports in modules.items():
        if name in exports:
            value = getattr(import_module(f".{module}", package), name)
            namespace[name] = value
            return value
    raise AttributeError(f"module {package!r} has no attribute {name!r}")
