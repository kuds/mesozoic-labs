"""The neutral-control pairs that checkpoint screens reuse within a run."""

import json
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import mujoco
import pytest

from examples.nanaimoteuthis_haggarti import evaluate_hold, physics
from examples.nanaimoteuthis_haggarti.hold import FinHoldEnv
from examples.shared import marine_plant, zero_cache
from examples.shared.swimming import FIN, SwimmingEnv
from examples.shared.train_marine import Task
from examples.shared.zero_cache import ROLLOUT_SOURCES, SPECIES_SOURCES, ZeroCache, pair_key, rollout_sources

from .notebook_cells import REPO_ROOT

KEUPPIA = "keuppia_levante"


@pytest.fixture
def short_trials(monkeypatch):
    """Keep every rollout real but end it after a few decisions."""
    monkeypatch.setattr(FinHoldEnv, "max_steps", 12)
    original = SwimmingEnv.step

    def short(env, action):
        if env.steps == 7:
            env.data.warning.number[0] = 1
        return original(env, action)

    monkeypatch.setattr(SwimmingEnv, "step", short)


def _files(directory):
    return {path.name: path.read_bytes() for path in sorted(directory.iterdir())}


@pytest.mark.parametrize(("species", "behavior"), [(FIN, "hold"), (KEUPPIA, "follow_direction")])
def test_a_cached_pair_equals_a_fresh_computation_exactly(tmp_path, monkeypatch, short_trials, species, behavior):
    task = Task(species, behavior)
    cache = ZeroCache(tmp_path / "cache")
    first = cache.pair(9001, tmp_path / "first", task=task, record_forces=True)
    fresh = evaluate_hold.evaluate_pair(
        "zero", None, 9001, tmp_path / "fresh", record_forces=True, env_factory=task.factory
    )
    monkeypatch.setattr(evaluate_hold, "evaluate_pair", lambda *args, **kwargs: pytest.fail("recomputed"))
    cached = cache.pair(9001, tmp_path / "cached", task=task, record_forces=True)
    assert first == fresh == cached
    assert json.dumps(cached, sort_keys=True) == json.dumps(fresh, sort_keys=True)
    # The same traces, byte for byte, and for the fin Hold the same motion plot.
    assert _files(tmp_path / "cached") == _files(tmp_path / "fresh") == _files(tmp_path / "first")
    assert (tmp_path / "cached" / "zero-9001.png").is_file() == (species == FIN)
    with pytest.raises(FileExistsError):
        cache.pair(9001, tmp_path / "cached", task=task, record_forces=True)


def test_a_full_length_cached_pair_reproduces_its_published_screen(tmp_path, monkeypatch):
    """Keuppia's neutral Hold fails at 19 s, so the whole rollout stays short."""
    task = Task(KEUPPIA)
    fresh = evaluate_hold.evaluate_pair("zero", None, 9001, tmp_path / "fresh", env_factory=task.factory)
    cache = ZeroCache(tmp_path / "cache")
    cache.pair(9001, tmp_path / "first", task=task, record_forces=False)
    monkeypatch.setattr(evaluate_hold, "evaluate_pair", lambda *args, **kwargs: pytest.fail("recomputed"))
    cached = cache.pair(9001, tmp_path / "cached", task=task, record_forces=False)
    assert cached == fresh and cached["4ms"]["first_failure"] == "depth"
    assert _files(tmp_path / "cached") == _files(tmp_path / "fresh")


def test_any_changed_key_component_misses_the_cache(tmp_path, monkeypatch):
    task, seed = Task(FIN), 9001
    base = pair_key(task, seed, False)
    cache = ZeroCache(tmp_path / "cache")
    path = cache.directory / zero_cache._entry_name(base)
    zero_cache.store(path, {"key": base, "pair": {}, "traces": {}})
    assert cache._lookup(base) is None  # an entry without both traces is never served
    entry = {"key": base, "pair": {"kind": "zero"}, "traces": {"4ms": "{}", "1ms": "{}"}}
    zero_cache.store(path, entry)
    assert cache._lookup(base) == entry

    sources = tmp_path / "sources"
    for name in ROLLOUT_SOURCES:
        (sources / name).parent.mkdir(parents=True, exist_ok=True)
        (sources / name).write_bytes((REPO_ROOT / name).read_bytes())

    def comment(patch):
        hold = sources / "examples/nanaimoteuthis_haggarti/hold.py"
        hold.write_text(hold.read_text() + "# A comment\n")
        patch.setattr(zero_cache, "_ROOT", sources)

    def gain(patch):
        patch.setitem(physics.GAINS, "flap", (2 * physics.GAINS["flap"][0], physics.GAINS["flap"][1]))
        marine_plant._current_plant.cache_clear()

    changes = {
        "species": lambda patch: pair_key(Task(KEUPPIA), seed, False),
        "behavior": lambda patch: pair_key(Task(FIN, "recover"), seed, False),
        "seed": lambda patch: pair_key(task, seed + 1, False),
        "record_forces": lambda patch: pair_key(task, seed, True),
        "command_metadata": lambda patch: patch.setattr(Task, "command_metadata", property(lambda self: {"v": 3})),
        "timesteps_ms": lambda patch: patch.setattr(zero_cache, "TIMESTEPS_MS", (4, 2)),
        "decision_s": lambda patch: patch.setattr(zero_cache, "DECISION_S", 0.2),
        "plant_sha256": gain,
        "sources_sha256": comment,
        "packages": lambda patch: patch.setattr(mujoco, "__version__", "0.0.0"),
        "platform": lambda patch: patch.setattr(zero_cache.platform, "libc_ver", lambda: ("glibc", "0.0")),
    }
    assert set(changes) | {"schema"} == set(base)
    try:
        for component, change in changes.items():
            with monkeypatch.context() as patch:
                key = change(patch) or pair_key(task, seed, False)
                assert key[component] != base[component], component
                assert cache._lookup(key) is None, component
            marine_plant._current_plant.cache_clear()
            assert pair_key(task, seed, False) == base
        for name, value in (("machine", "other"), ("python_version", "0.0.0"), ("libc_ver", ("musl", "1.0"))):
            with monkeypatch.context() as patch:
                patch.setattr(zero_cache.platform, name, lambda value=value: value)
                assert cache._lookup(pair_key(task, seed, False)) is None, name
    finally:
        marine_plant._current_plant.cache_clear()
    # A different key stored under the same file name is never served.
    zero_cache.store(path, dict(entry, key=dict(base, seed=seed + 1)))
    assert cache._lookup(base) is None


def test_a_fin_key_reads_none_of_keuppias_sources(tmp_path, monkeypatch):
    """A fin-swimmer run on Colab has a sparse checkout without Keuppia's folder."""
    base = pair_key(Task(FIN), 9001, False)
    for name in rollout_sources(FIN):
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_bytes((REPO_ROOT / name).read_bytes())
    monkeypatch.setattr(zero_cache, "_ROOT", tmp_path)
    assert not (tmp_path / "examples/keuppia_levante").exists()
    assert pair_key(Task(FIN), 9001, False) == base
    with pytest.raises(FileNotFoundError, match="keuppia_levante"):
        pair_key(Task(KEUPPIA), 9001, False)


def test_a_continued_run_reads_its_source_run_cache(tmp_path, short_trials):
    task = Task(FIN)
    source = ZeroCache.for_run(tmp_path / "first")
    source.pair(9001, tmp_path / "first" / "evaluation", task=task, record_forces=False)
    for checkpoint in (tmp_path / "first" / "hold.zip", tmp_path / "first" / "checkpoints" / "hold-512.zip"):
        cache = ZeroCache.for_run(tmp_path / "second", checkpoint)
        assert source.directory in cache.fallbacks and cache.directory not in cache.fallbacks
    assert cache._lookup(pair_key(task, 9001, False)) is not None
    # The continued run keeps its own copy, so it no longer depends on the source run.
    assert _files(cache.directory) == _files(source.directory)
    assert ZeroCache.for_run(tmp_path / "first", tmp_path / "first" / "hold.zip").fallbacks == ()


def _write_many(path, entry, count):
    for _ in range(count):
        zero_cache.store(path, entry)
        assert json.loads(path.read_text()) == entry


def test_concurrent_writers_leave_one_complete_entry(tmp_path):
    """Screens run their starts in a spawn process pool."""
    path = tmp_path / "cache" / "entry.json"
    entry = {"key": {"seed": 1}, "pair": {"samples": list(range(200_000))}, "traces": {"4ms": "x" * 400_000}}
    with ProcessPoolExecutor(4, mp_context=get_context("spawn")) as pool:
        for future in [pool.submit(_write_many, path, entry, 10) for _ in range(4)]:
            future.result()
    assert json.loads(path.read_text()) == entry
    assert [p.name for p in path.parent.iterdir()] == ["entry.json"]


_TRACE = """
import json, sys
from pathlib import Path

import numpy as np

import examples.nanaimoteuthis_haggarti.evaluate_hold
from examples.nanaimoteuthis_haggarti.hold import FinHoldEnv
from examples.shared.swimming import BEHAVIORS, FIN, SwimmingEnv

species = sys.argv[1]
envs = [FinHoldEnv(on_episode=lambda trace: None, record_forces=True)] if species == FIN else []
envs += [SwimmingEnv(species, b, on_episode=lambda trace: None, record_forces=True) for b in BEHAVIORS]
for env in envs:
    with env:
        env.reset(seed=1)
        env.step(np.zeros(4, np.float32))
root = Path.cwd().resolve()
files = {Path(m.__file__).resolve() for m in list(sys.modules.values()) if getattr(m, "__file__", None)}
print(json.dumps(sorted(str(path.relative_to(root)) for path in files if path.is_relative_to(root))))
"""


@pytest.mark.parametrize("species", [FIN, KEUPPIA])
def test_the_listed_sources_cover_every_module_a_zero_pair_imports(species):
    # A fresh interpreter, so modules imported only by the trainer or by pytest do not count.
    result = subprocess.run(
        [sys.executable, "-c", _TRACE, species], cwd=REPO_ROOT, capture_output=True, text=True, check=True
    )
    imported = set(json.loads(result.stdout))
    assert "examples/shared/swimming.py" in imported
    # Each species' own files are listed for it alone.
    assert ("examples/keuppia_levante/swim.py" in imported) == (species == KEUPPIA)
    assert imported <= set(rollout_sources(species))
    assert not set(ROLLOUT_SOURCES) & {name for names in SPECIES_SOURCES.values() for name in names}
    assert all((REPO_ROOT / name).is_file() for name in rollout_sources(species))
