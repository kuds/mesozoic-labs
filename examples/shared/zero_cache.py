"""Reuse each start's neutral-control pair across a run's checkpoint screens. See SWIMMING.md.

Every screen repeats the zero-action pair for each start, at 4 ms and 1 ms, and on
one machine those rollouts come out bit for bit the same each time. The first
screen of a run stores each pair and its two traces in the run directory. Later
screens, and runs that continue one of its checkpoints, copy them while every input
that defines the rollout is unchanged: species, behavior, seed, timesteps, decision
interval, command metadata, force recording, the plant fingerprint, the source files
below, the MuJoCo and NumPy versions, and the machine type, Python and C library.
The key names the sources as this process imported them. If the checkout changes
under a running process, its pairs are simulated again and never stored.

The key omits the BLAS kernel that OpenBLAS selects for each CPU, which can move
the last bits. After a Colab session resumes on a different CPU, a copied pair can
differ from a fresh one: by at most 2.3e-14 relative, with the same verdicts, in the
fin swimmer's pairs measured.
"""

import hashlib
import json
import platform
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import mujoco
import numpy as np

from environments.shared.file_io import atomic_write_bytes, atomic_write_json
from examples.nanaimoteuthis_haggarti import evaluate_hold

from .marine_plant import current_plant
from .swim_observation import DECISION_S

if TYPE_CHECKING:
    from .train_marine import Task

ZERO_CACHE_SCHEMA = "marine.zero-pair/v1"
TIMESTEPS_MS = (4, 1)
_ROOT = Path(__file__).resolve().parents[2]
# Every repository module a zero-action pair imports (a test traces them), the MJCF
# it compiles, the trainer's environment factory and this cache. Raw bytes, so even
# a comment edit recomputes the pairs once rather than risk a stale result.
ROLLOUT_SOURCES = (
    "environments/__init__.py",
    "environments/shared/__init__.py",
    "environments/shared/actuator_bounds.py",
    "environments/shared/command_frame.py",
    "environments/shared/direction_commands.py",
    "environments/shared/file_io.py",
    "environments/shared/heading_observation.py",
    "environments/shared/model_id.py",
    "environments/shared/paths.py",
    "environments/shared/species_names.py",
    "environments/shared/swimmer_config.py",
    "examples/__init__.py",
    "examples/nanaimoteuthis_haggarti/__init__.py",
    "examples/nanaimoteuthis_haggarti/evaluate_hold.py",
    "examples/nanaimoteuthis_haggarti/hold.py",
    "examples/nanaimoteuthis_haggarti/model.xml",
    "examples/nanaimoteuthis_haggarti/motion.py",
    "examples/nanaimoteuthis_haggarti/motion_plot.py",
    "examples/nanaimoteuthis_haggarti/physics.py",
    "examples/nanaimoteuthis_haggarti/strokes.py",
    "examples/nanaimoteuthis_haggarti/surfaces.xml",
    "examples/shared/__init__.py",
    "examples/shared/hydrodynamics.py",
    "examples/shared/marine_plant.py",
    "examples/shared/still_seawater.xml",
    "examples/shared/swim_observation.py",
    "examples/shared/swim_screen.py",
    "examples/shared/swimming.py",
    "examples/shared/train_marine.py",
    "examples/shared/zero_cache.py",
)
# Only Keuppia's rollouts read these. A fin-swimmer run on Colab has a sparse
# checkout without them.
SPECIES_SOURCES = {
    "keuppia_levante": (
        "examples/keuppia_levante/__init__.py",
        "examples/keuppia_levante/model.xml",
        "examples/keuppia_levante/swim.py",
    ),
}


def rollout_sources(species: str) -> tuple[str, ...]:
    return ROLLOUT_SOURCES + SPECIES_SOURCES.get(species, ())


def source_digests() -> dict[str, str]:
    """The SHA-256 of every listed source the checkout holds now."""
    names = [*ROLLOUT_SOURCES, *(name for species in SPECIES_SOURCES.values() for name in species)]
    return {name: hashlib.sha256(path.read_bytes()).hexdigest() for name in names if (path := _ROOT / name).is_file()}


# Read as this process imports the rollout modules, so that a key describes the
# code that runs, even after the checkout changes under a long run.
LOADED_SOURCES = source_digests()


def sources_sha256(species: str) -> str:
    """Digest the species' rollout sources as this process imported them."""
    digest = hashlib.sha256()
    for name in rollout_sources(species):
        if name not in LOADED_SOURCES:
            raise FileNotFoundError(f"{species} rollouts need {name}, which the checkout lacked")
        digest.update(name.encode() + b"\0" + bytes.fromhex(LOADED_SOURCES[name]))
    return digest.hexdigest()


def sources_unchanged(species: str) -> bool:
    """Whether the species' rollout sources on disk are still those this process imported."""
    current = source_digests()
    return all(current.get(name) == LOADED_SOURCES.get(name) for name in rollout_sources(species))


def pair_key(task: "Task", seed: int, record_forces: bool) -> dict:
    """Everything that determines a zero-action pair and its traces."""
    return {
        "schema": ZERO_CACHE_SCHEMA,
        "species": task.species,
        "behavior": task.behavior,
        "seed": seed,
        "timesteps_ms": list(TIMESTEPS_MS),
        "decision_s": DECISION_S,
        "command_metadata": task.command_metadata,
        "record_forces": record_forces,
        "plant_sha256": current_plant(task.species)["sha256"],
        "sources_sha256": sources_sha256(task.species),
        "packages": {"mujoco": mujoco.__version__, "numpy": np.__version__},
        # The C library supplies the math functions, so a new image can move the last bits.
        "platform": {
            "machine": platform.machine(),
            "python": platform.python_version(),
            "libc": "-".join(platform.libc_ver()),
        },
    }


def _entry_name(key: dict) -> str:
    digest = hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()[:16]
    return f"{key['species']}-{key['behavior']}-{key['seed']}-{digest}.json"


def store(path: Path, entry: dict) -> None:
    """Publish one complete entry. Concurrent writers of the same key each replace it whole."""
    atomic_write_json(path, entry, indent=None, allow_nan=False)


@dataclass(frozen=True)
class ZeroCache:
    """A run's cache, plus read-only caches of the runs whose checkpoints it continues."""

    directory: Path
    fallbacks: tuple[Path, ...] = ()

    @classmethod
    def for_run(cls, output: Path, checkpoint: Path | None = None) -> "ZeroCache":
        """Also read the cache beside a continued checkpoint (``<run>/hold.zip`` or ``<run>/checkpoints/*.zip``)."""
        directory = output / "zero_cache"
        sources = () if checkpoint is None else (checkpoint.parent, checkpoint.parent.parent)
        candidates = dict.fromkeys(path / "zero_cache" for path in sources)
        return cls(directory, tuple(path for path in candidates if path != directory and path.is_dir()))

    def _lookup(self, key: dict) -> dict | None:
        name = _entry_name(key)
        for directory in (self.directory, *self.fallbacks):
            try:
                entry = json.loads((directory / name).read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if not isinstance(entry, dict):
                continue
            traces = entry.get("traces")
            if (
                entry.get("key") == key
                and isinstance(entry.get("pair"), dict)
                and isinstance(traces, dict)
                and all(isinstance(traces.get(f"{ms}ms"), str) for ms in TIMESTEPS_MS)
            ):
                if directory != self.directory:
                    self._store(name, entry)
                return entry
        return None

    def _store(self, name: str, entry: dict) -> None:
        # A cache that cannot be written only costs the next screen a recomputation.
        try:
            store(self.directory / name, entry)
        except OSError as exc:
            warnings.warn(f"Could not cache the zero-action pair {name}: {exc}", stacklevel=2)

    def pair(self, seed: int, output: Path, *, task: "Task", record_forces: bool) -> dict:
        """The zero-action pair and its traces in *output*, as evaluate_pair would write them."""

        def simulate() -> dict:
            pair: dict = evaluate_hold.evaluate_pair(
                "zero", None, seed, output, record_forces=record_forces, env_factory=task.factory
            )
            return pair

        if not sources_unchanged(task.species):
            # The modules in memory and the files on disk differ, so no key describes this rollout.
            warnings.warn(
                "The checkout changed after this process imported its rollout sources. "
                f"Simulating the neutral pair for start {seed} without the zero-action cache.",
                stacklevel=2,
            )
            return simulate()
        key = pair_key(task, seed, record_forces)
        entry = self._lookup(key)
        prefix = f"zero-{seed}"
        if entry is None:
            fresh = simulate()
            traces = {f"{ms}ms": (output / f"{prefix}-{ms}ms.json").read_bytes().decode() for ms in TIMESTEPS_MS}
            # Model files are read during the rollout, so check again before publishing it.
            if sources_unchanged(task.species):
                self._store(_entry_name(key), {"key": key, "pair": fresh, "traces": traces})
            return fresh
        if any((output / f"{prefix}{suffix}").exists() for suffix in ("-4ms.json", "-1ms.json", ".png")):
            raise FileExistsError(f"Choose a fresh directory for {prefix}")
        for ms in TIMESTEPS_MS:
            atomic_write_bytes(output / f"{prefix}-{ms}ms.json", entry["traces"][f"{ms}ms"].encode())
        if task.factory is evaluate_hold.FinHoldEnv:
            # As evaluate_pair draws it, from the same traces.
            evaluate_hold.plot_motion(
                [json.loads(entry["traces"][f"{ms}ms"]) for ms in TIMESTEPS_MS], output / f"{prefix}.png"
            )
        pair: dict = entry["pair"]
        return pair
