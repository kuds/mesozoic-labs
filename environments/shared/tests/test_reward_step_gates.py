"""Every reward is step-free after its declared step gates (decision D-D83).

A reward term that reads the episode step count makes the task depend on a number the observation does not show. Each
env declares such terms with ``reward_step_gates()`` (:mod:`environments.shared.reward_step_gates`). On every model's
every stage, this module checks:

1. The declarations equal :data:`STEP_GATE_ALLOWLIST`. A new step gate, or a gate moved to another step, fails here
   until it is added. The allowlist is expected only to shrink: it lists the gates D-D83 means to remove.
2. The same state, scored as at each step ``j`` of a grid (:func:`_grid`), earns
   * on each declared term, the same value at every ``j`` after that term's own last gated step;
   * on every other ``reward_*`` term, the same value at every ``j``;
   * on what is left of the reward once the declared terms are taken out, the same value at every ``j`` (to
     :data:`_RESIDUAL_TOLERANCE`: the subtraction rounds), so a gate with no info key of its own is seen too;
   * on the reward itself, the same value to the last bit at every ``j`` after the last declared step ``S``.

   The state is the one the reward finds inside ``step()``. As ``step()`` enters ``_reward_with_command_tracking``
   it is deep-copied with the action it prices (:func:`_stashing_reward`): the filtered command on a filtered stage,
   and the stand block's weights at a live zero command. Scored at the step it was taken, the copy must reproduce
   ``step()``'s reward to the last bit, and the check asserts that first. To score it at ``j``, a further copy has
   its step count moved, with the step tags shifted by as much (:data:`_STEP_TAGS`), the MuJoCo clock and the command
   clock (:func:`_retag`). Not scored: the fall penalty (a snapshot is never a terminal step). The action is held,
   so a clock inside the action mapping (the Triceratops robot's guide) is not moved. The command stages are also
   rolled from a reset that draws a stop, so their stand blocks are scored. Each stage is snapshotted at the spawn
   pop, in the settle, at a settled stance, and 5 and 30 steps after ``S``.
3. Scoring writes no step-dependent memory after ``S``: the copy's attributes, compared recursively (random
   generators by their state), are the same at every grid step after ``S``. The settled width latch writes its
   target at ``j == S``, which a reward comparison at a single step cannot see.
4. The guard's power and reach: with each allowlisted declaration removed, check 2 fails; the Velociraptor's
   snapshots hold a landing its settle charge prices, without which its gate could not be seen; and an attribute
   that follows the step count is one :func:`_retag` moves or one listed as no step count the reward reads
   (:data:`_NOT_STEP_COUNTS`). An attribute follows it when, at steps 5 and 30 of some rollout, it is an int equal to
   ``k`` or ``k - 1`` (or those times the physics substeps) or a float equal to ``k * dt`` or ``(k - 1) * dt``,
   anywhere in the env's attributes: nested objects, dicts and sequences, not arrays.
5. Screen MST-1's three arms on the T. rex hold declare no step gate, and checks 2 and 3 pass
   on them (:data:`_MST1_ARMS`).

The grid holds the first steps, a few fixed steps (50, 300, 400, 600, 999), the known settle steps, the step-like
settings of a freshly reset env (an int attribute named ``*_step`` or ``*_steps``, a duration named ``*_s`` over the
control step; the step tags and clocks left out) and each declared last step, each with its neighbours, the step
``2 * last_step + 3`` of each declared gate, and the episode's last two steps. It is a grid, not every step: a gate
whose window falls between its points is not seen, and neither is a new rule inside a declared term's own window (the
term is compared only after its last step).

Out of scope, by construction: what :mod:`environments.shared.reward_step_gates` lists as not covered (hidden memory
that is not a step count, the Triceratops robot's guide clock in the action mapping, the tracking window's fill,
schedules drawn at reset, first-step initialisation). ``docs/KNOWN_ISSUES.md`` records them.
"""

from __future__ import annotations

import copy
import dataclasses
import math
from collections import deque
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from functools import partial
from types import BuiltinFunctionType, FunctionType, MethodType, ModuleType
from typing import Any, NamedTuple

import mujoco
import numpy as np
import pytest

from environments.shared.config import build_env
from environments.shared.model_id import ModelId
from environments.shared.reward_step_gates import RewardStepGate, last_gated_step
from environments.shared.species_names import model_ids
from environments.shared.stage_manifest import load_stage_manifest

#: The declared step gates, model -> stage -> {term: last_step}. Decision D-D83 means to empty it; do not add to it
#: without a recorded decision.
STEP_GATE_ALLOWLIST: dict[str, dict[str, dict[str, int]]] = {
    "tyrannosaurus_rex/anatomical": {
        "recover": dict.fromkeys(
            ("reward_stance_width", "reward_lateral_lean", "reward_stance_stagger", "reward_stance_cop_band"), 140
        ),
        "locomote": dict.fromkeys(
            ("reward_stance_width", "reward_lateral_lean", "reward_stance_stagger", "reward_stance_cop_band"), 200
        ),
        "follow_direction": dict.fromkeys(
            ("reward_stance_width", "reward_lateral_lean", "reward_stance_stagger", "reward_stance_cop_band"), 200
        ),
    },
    "velociraptor_mongoliensis/anatomical": {
        "hold": {"reward_floor_impact": 100},
        "recover": {"reward_floor_impact": 100},
        "locomote": {"reward_floor_impact": 100},
        "follow_direction": {"reward_floor_impact": 100},
    },
    "compsognathus_longipes/anatomical": {
        "hold": {"reward_stance_width": 200},
        "recover": {"reward_stance_width": 400},
        "locomote": {"reward_stance_width": 200},
        "follow_direction": {"reward_stance_width": 200},
    },
}

#: Settle steps the stages are known to use; each is scored with its neighbours on every stage.
_KNOWN_SETTLE_STEPS = (10, 24, 75, 100, 140, 200, 400)
#: Rollout steps at which the state is snapshotted on every stage: the spawn pop (the Velociraptor lands at 2.1-2.2 BW
#: on steps 5-6 of seed 3042 and at 2.3 BW on steps 4-5 of its drawn stand; the rollout charges nothing there, inside
#: the reset grace, but the 2.0 BW settle charge prices that force when the state is scored at steps 11-100), the
#: settle, a settled stance. A stage that declares gates is also snapshotted 5 and 30 steps after its last one, once
#: any latch has fired.
_SNAPSHOT_STEPS = (3, 5, 30, 150)
#: The reset the grid's settings are read from (:func:`_grid`).
_GRID_SEED = 3042
#: How far the reward with the declared terms taken out may move between steps: the subtraction rounds.
_RESIDUAL_TOLERANCE = 1e-12
#: The integer types a step tag can hold.
_INT_TYPES = (int, np.integer)
#: The step tags, as dotted attribute paths from the env: ints that hold the step count they were written at, which a
#: cache compares with ``_step_count`` to tell a fresh value from a stale one. :func:`_retag` shifts each that is set
#: (not negative) by as much as the step count, so a fresh tag stays fresh and a stale one stale; the memory comparison
#: leaves them out. ``test_every_attribute_that_counts_steps_is_moved`` finds any other attribute that follows it.
_STEP_TAGS = (
    "_step_count",
    "_substep_contact_step",
    "_policy_action_step",
    "_support_geom_counts_step",
    "_cop_band_reader._step",
)
#: The command clock: the time (``step * dt``) the command controller was last advanced to, and its copy in the
#: tracking metrics the reward writes. :func:`_retag` moves the first two (the event start stays put: the reset's
#: event began at step 0, and a gate on the time since it is a step gate); memory comparisons leave all three out.
_COMMAND_CLOCK_PATHS = ("_command_state.time_s", "direction_controller._last_time_s", "_command_metrics.command_time_s")
#: Attributes that follow the step count from reset but are no step count a reward term reads, so scoring leaves them
#: where they are: the tracking window's fill (its sample count and ring index, ``k - 1`` until the window is full;
#: decision D-D65 (3) accepted the fill, which ``reward_step_gates`` lists as not covered) and the tracking dwell
#: (in-tolerance time since the command event began, ``(k - 1) * dt`` on a stand that has held since reset; the reward
#: advances it and no term reads it).
_NOT_STEP_COUNTS = ("_tracking_window._count", "_tracking_window._next", "_tracking_dwell_s")
#: Attributes that hold code, not state.
_CODE_TYPES = (FunctionType, MethodType, BuiltinFunctionType, partial)
#: Values the memory comparison reduces to their type's name: the MuJoCo model (shared by every copy, see
#: :func:`_copy`) and data (its clock is moved; the reward reads it, it does not write it), modules, classes and code.
#: Any other value with no attributes fails the comparison, so a new opaque type is a deliberate choice.
_OPAQUE_TYPES = (mujoco.MjModel, mujoco.MjData, ModuleType, type, *_CODE_TYPES)

_ENVS: dict[tuple[str, str], Any] = {}


class _Scored(NamedTuple):
    reward: float
    info: dict[str, Any]
    memory: Any


class _Snapshot(NamedTuple):
    """The state the reward found at rollout step ``step``, the action it priced and the reward ``step()`` returned."""

    label: str
    run: str
    step: int
    state: Any
    action: np.ndarray
    reward: float


@pytest.fixture(scope="module", autouse=True)
def _close_envs() -> Iterator[None]:
    """Close the module's envs when it ends, so the rest of the suite does not carry them."""
    yield
    for env in _ENVS.values():
        env.close()
    _ENVS.clear()


def _stages() -> list[tuple[ModelId, str]]:
    return [(model_id, entry.id) for model_id in model_ids() for entry in load_stage_manifest(model_id).stages]


def _allowlisted() -> list[tuple[ModelId, str]]:
    return [
        (ModelId(*model.split("/")), stage) for model, stages in STEP_GATE_ALLOWLIST.items() for stage in sorted(stages)
    ]


def _env(model_id: ModelId, stage: str) -> Any:
    key = (str(model_id), stage)
    if key not in _ENVS:
        _ENVS[key] = build_env(model_id, stage)
    return _ENVS[key]


def _copy(env: Any) -> Any:
    """A deep copy of *env* that shares its MjModel.

    The model is shared on the understanding that the reward reads nothing a step or a reset writes into it (the
    Triceratops robot scales its actuator gains inside ``step()``, and episode physics rewrites the model at reset):
    the fidelity check at ``j == k`` is what holds the copy to that.
    """
    return copy.deepcopy(env, {id(env.model): env.model})


def _owners(env: Any) -> list[tuple[str, Any]]:
    """The env and the objects its attributes hold, one level down, with their paths (``""`` for the env)."""
    owners: list[tuple[str, Any]] = [("", env)]
    for name, value in vars(env).items():
        if isinstance(value, type) or not hasattr(value, "__dict__"):
            continue
        owners.append((name, value))
    return owners


def _attributes(env: Any) -> Iterator[tuple[str, Any]]:
    """Every attribute of the env and of the objects it holds one level down, as ``(path, value)``."""
    for owner_path, owner in _owners(env):
        for name, value in vars(owner).items():
            yield (f"{owner_path}.{name}" if owner_path else name), value


def _step_settings(env: Any) -> set[int]:
    """The step-like settings of the env: an int attribute named ``*_step`` or ``*_steps``, a duration ``*_s`` over dt.

    Read on a freshly reset env (:func:`_grid`), with the step tags and the clocks left out, so the grid does not
    depend on where the env was last stepped.
    """
    found: set[int] = set()
    dt = float(env.dt)
    for path, value in _attributes(env):
        name = path.rpartition(".")[2]
        if path in (*_STEP_TAGS, *_COMMAND_CLOCK_PATHS, *_NOT_STEP_COUNTS) or isinstance(value, bool):
            continue
        if name.endswith(("_step", "_steps")) and isinstance(value, _INT_TYPES):
            found.add(int(value))
        elif name.endswith("_s") and isinstance(value, (float, np.floating, *_INT_TYPES)):
            if math.isfinite(float(value)):
                found.add(round(float(value) / dt))
    return found


def _grid(env: Any, gates: tuple[RewardStepGate, ...]) -> list[int]:
    """The step counts each state is scored at (see the module docstring), within the episode. Resets the env."""
    env.reset(seed=_GRID_SEED)
    last = int(env.max_episode_steps)
    centres = {*_KNOWN_SETTLE_STEPS, *_step_settings(env), *(gate.last_step for gate in gates)}
    steps = {1, 2, 3, 5, 50, 300, 400, 600, 999, last - 1, last}
    for centre in centres:
        steps.update({centre - 1, centre, centre + 1, centre + 2})
    for gate in gates:
        steps.add(2 * gate.last_step + 3)
    return sorted(step for step in steps if 1 <= step <= last)


def _resolve(env: Any, path: str) -> tuple[Any, str]:
    """The object that holds the attribute at the dotted *path* from *env* (None if a link is missing), and its name."""
    *links, name = path.split(".")
    owner = env
    for link in links:
        owner = getattr(owner, link, None)
    return owner, name


def _retag(env: Any, old: int, new: int) -> set[str]:
    """Move the step count from *old* to *new*, the step tags by as much, the MuJoCo clock and the command clock.

    Returns the shifted tags' paths (:data:`_STEP_TAGS`).
    """
    moved = set()
    for path in _STEP_TAGS:
        owner, name = _resolve(env, path)
        value = getattr(owner, name, None)
        if isinstance(value, _INT_TYPES) and not isinstance(value, bool) and value >= 0:
            setattr(owner, name, int(value) + new - old)
            moved.add(path)
    assert env._step_count == new, (env._step_count, old, new)
    shift = (new - old) * env.dt
    env.data.time += shift
    state = getattr(env, "_command_state", None)
    if state is not None:
        env._command_state = dataclasses.replace(state, time_s=state.time_s + shift)
        env.direction_controller._last_time_s += shift
    return moved


def _normalized(value: Any, path: str, skip: set[str], seen: set[int]) -> Any:
    """A comparable copy of *value*: numbers by their bits, arrays by their bytes, objects by their attributes."""
    if path in skip:
        return "<moved>"
    if isinstance(value, _OPAQUE_TYPES):
        return f"<{type(value).__name__}>"
    if value is None or isinstance(value, (bool, str)):
        return value
    if isinstance(value, (float, np.floating)):
        return ("float", float(value).hex())
    if isinstance(value, _INT_TYPES):
        return int(value)
    if isinstance(value, np.ndarray):
        return ("array", value.dtype.str, value.shape, value.tobytes())
    if isinstance(value, np.dtype):
        return ("dtype", value.str)
    if isinstance(value, slice):
        return ("slice", *(_normalized(part, path, skip, seen) for part in (value.start, value.stop, value.step)))
    if id(value) in seen:
        return "<seen>"
    seen.add(id(value))
    if isinstance(value, np.random.Generator):
        return ("Generator", _normalized(value.bit_generator.state, f"{path}.bit_generator", skip, seen))
    if isinstance(value, np.random.SeedSequence):
        return ("SeedSequence", repr(value.entropy), value.spawn_key, value.pool_size, value.n_children_spawned)
    if isinstance(value, dict):
        return {str(key): _normalized(item, f"{path}.{key}", skip, seen) for key, item in value.items()}
    if isinstance(value, (list, tuple, deque)):
        return [_normalized(item, f"{path}[{index}]", skip, seen) for index, item in enumerate(value)]
    if isinstance(value, (set, frozenset)):
        return sorted(repr(item) for item in value)
    try:
        attributes = vars(value)
    except TypeError:
        raise TypeError(
            f"{path}: the memory comparison cannot read a {type(value).__qualname__}; teach _normalized to compare "
            "it, or add it to _OPAQUE_TYPES"
        ) from None
    return (
        type(value).__name__,
        {name: _normalized(item, f"{path}.{name}", skip, seen) for name, item in attributes.items()},
    )


def _memory(env: Any, skip: set[str]) -> dict[str, Any]:
    """The env's attributes, recursively, the moved step tags and the command clock left out."""
    seen: set[int] = set()
    return {name: _normalized(value, name, skip, seen) for name, value in vars(env).items()}


@contextmanager
def _stashing_reward(env: Any) -> Iterator[dict[str, Any]]:
    """While held, *env*'s reward stashes a copy of the env as it finds it, and the action it prices."""
    stash: dict[str, Any] = {}
    cls = type(env)
    reward: Callable[[Any, np.ndarray], tuple[float, dict[str, Any]]] = cls._reward_with_command_tracking

    def stashing(self: Any, action: np.ndarray) -> tuple[float, dict[str, Any]]:
        if self is env:
            stash["state"] = _copy(self)
            stash["action"] = np.array(action, dtype=np.float64, copy=True)
        return reward(self, action)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(cls, "_reward_with_command_tracking", stashing)
        yield stash


def _score(snapshot: _Snapshot, step: int, *, memory: bool = False) -> _Scored:
    """The reward and info ``step()`` would give the snapshot's state at step count *step*."""
    scored = _copy(snapshot.state)
    moved = _retag(scored, snapshot.step, step)
    assert "_step_count" in moved
    reward, info = scored._reward_with_command_tracking(snapshot.action.copy())
    skip = {*_STEP_TAGS, *_COMMAND_CLOCK_PATHS}
    return _Scored(float(reward), dict(info), _memory(scored, skip) if memory else None)


def _stand_seed(env: Any) -> int | None:
    """The first seed from 3042 whose reset draws a live zero command (a stand), or None on a stage without one."""
    if not env._stand_weights:
        return None
    for seed in range(3042, 3442):
        env.reset(seed=seed)
        if env._live_zero_command():
            return seed
    raise AssertionError("no stand drawn in 400 resets")


def _snapshots(env: Any, settle: int) -> Iterator[_Snapshot]:
    """Roll the stage from a few resets (a drawn stand among them), yielding the state its reward found at each
    snapshot step that did not end the episode."""
    steps = set(_SNAPSHOT_STEPS) | ({settle + 5, settle + 30} if settle else set())
    rng = np.random.default_rng(0)
    runs = [(3042, 0.0), (3043, 0.15)]
    stand = _stand_seed(env)
    if stand is not None:
        runs.append((stand, 0.0))
    for seed, noise in runs:
        env.reset(seed=seed)
        for k in range(1, max(steps) + 1):
            action = (
                np.clip(rng.normal(0.0, noise, env.action_space.shape), -1.0, 1.0)
                if noise
                else np.zeros(env.action_space.shape)
            )
            if k in steps:
                with _stashing_reward(env) as stash:
                    _, reward, terminated, truncated, _ = env.step(action)
            else:
                _, reward, terminated, truncated, _ = env.step(action)
            if terminated or truncated:
                break
            if k in steps:
                assert stash["state"]._step_count == k
                run = f"seed {seed} noise {noise}"
                yield _Snapshot(f"{run} step {k}", run, k, stash["state"], stash["action"], float(reward))


def _same(a: Any, b: Any) -> bool:
    if a is None or b is None:
        return a is b
    return bool(np.array_equal(np.asarray(a), np.asarray(b), equal_nan=True))


def _check_step_free(model_id: ModelId, stage: str, env: Any) -> int:
    """Check 2 and 3 of the module docstring on every snapshot of the stage; returns how many states were scored."""
    gates = env.reward_step_gates()
    declared = {gate.term: gate.last_step for gate in gates}
    settle = last_gated_step(gates)
    grid = _grid(env, gates)
    free = [step for step in grid if step > settle]
    scored_states = 0
    for snapshot in _snapshots(env, settle):
        where = f"{model_id} {stage} {snapshot.label}"
        exact = _score(snapshot, snapshot.step).reward
        assert exact.hex() == snapshot.reward.hex(), (
            f"{where}: scoring the stashed state at its own step gives {exact!r}, step() gave {snapshot.reward!r}"
        )
        scores = {step: _score(snapshot, step, memory=step > settle) for step in grid}
        assert all(math.isfinite(scored.reward) for scored in scores.values()), where
        terms = sorted(
            {key for scored in scores.values() for key in scored.info if key.startswith("reward_")} - {"reward_total"}
        )
        for term in terms:
            after = [step for step in grid if step > declared.get(term, 0)]
            first = scores[after[0]].info.get(term)
            moved = {
                step: scores[step].info.get(term) for step in after if not _same(scores[step].info.get(term), first)
            }
            assert not moved, (
                f"{where}: {term} changes with the step count after step {declared.get(term, 0)} "
                f"(at step {after[0]}: {first}; {moved})"
            )
        residual = {
            step: scored.reward - sum(float(scored.info.get(term, 0.0)) for term in declared)
            for step, scored in scores.items()
        }
        spread = max(residual.values()) - min(residual.values())
        assert spread <= _RESIDUAL_TOLERANCE, (
            f"{where}: the reward without the declared terms changes with the step count by {spread:.3g}: a step "
            f"gate with no info key of its own ({residual})"
        )
        rewards = {step: scores[step].reward for step in free}
        moved_rewards = {
            step: reward - rewards[free[0]] for step, reward in rewards.items() if reward != rewards[free[0]]
        }
        assert not moved_rewards, (
            f"{where}: the reward changes with the step count after step {settle}: {moved_rewards}"
        )
        baseline = scores[free[0]].memory
        for step in free[1:]:
            memory = scores[step].memory
            changed = sorted(name for name in baseline.keys() | memory.keys() if baseline.get(name) != memory.get(name))
            assert not changed, (
                f"{where}: scoring at step {step} writes {changed} differently from step {free[0]}: step-dependent "
                f"memory after the declared gates (or a step tag that _STEP_TAGS does not list)"
            )
        scored_states += 1
    return scored_states


@pytest.mark.parametrize(("model_id", "stage"), _stages(), ids=lambda value: str(value))
def test_declared_step_gates_match_the_allowlist(model_id: ModelId, stage: str) -> None:
    gates = _env(model_id, stage).reward_step_gates()
    assert all(isinstance(gate, RewardStepGate) for gate in gates)
    declared = {gate.term: gate.last_step for gate in gates}
    assert declared == STEP_GATE_ALLOWLIST.get(str(model_id), {}).get(stage, {}), (
        f"{model_id} {stage} declares {declared}; a new step gate needs a recorded decision (D-D83) before it is "
        "added to STEP_GATE_ALLOWLIST"
    )


@pytest.mark.parametrize(("model_id", "stage"), _stages(), ids=lambda value: str(value))
def test_reward_is_step_free_after_the_declared_gates(model_id: ModelId, stage: str) -> None:
    assert _check_step_free(model_id, stage, _env(model_id, stage)), f"{model_id} {stage}: no state was scored"


def _numbers(value: Any, path: str, seen: set[int]) -> Iterator[tuple[str, Any]]:
    """Every int and float held in *value*, as ``(path, number)``: through objects' attributes, dicts and sequences.

    Arrays, generators and :data:`_OPAQUE_TYPES` are not entered; a value already met is not walked again.
    """
    if isinstance(value, bool) or value is None or isinstance(value, (str, np.ndarray, np.random.Generator)):
        return
    if isinstance(value, (*_INT_TYPES, float, np.floating)):
        yield path, value
        return
    if isinstance(value, _OPAQUE_TYPES) or id(value) in seen:
        return
    seen.add(id(value))
    if isinstance(value, dict):
        items: Any = ((f"{path}.{key}", item) for key, item in value.items())
    elif isinstance(value, (list, tuple, deque)):
        items = ((f"{path}[{index}]", item) for index, item in enumerate(value))
    elif hasattr(value, "__dict__"):
        items = ((f"{path}.{name}" if path else name, item) for name, item in vars(value).items())
    else:
        return
    for item_path, item in items:
        yield from _numbers(item, item_path, seen)


def _followers(snapshot: _Snapshot) -> set[str]:
    """The paths whose number, at this snapshot, is one the step count ``k`` would give (see :func:`_numbers`)."""
    k = snapshot.step
    dt = float(snapshot.state.dt)
    substeps = max(int(getattr(snapshot.state, "frame_skip", 1)), 1)
    counts = {k, k - 1, k * substeps, (k - 1) * substeps}
    found = set()
    for path, number in _numbers(snapshot.state, "", set()):
        if isinstance(number, _INT_TYPES):
            if int(number) in counts:
                found.add(path)
        elif any(math.isclose(float(number), time, abs_tol=1e-9) for time in (k * dt, (k - 1) * dt)):
            found.add(path)
    return found


@pytest.mark.parametrize(("model_id", "stage"), _stages(), ids=lambda value: str(value))
def test_every_attribute_that_counts_steps_is_moved(model_id: ModelId, stage: str) -> None:
    """An attribute that follows the step count is one :func:`_retag` moves, or one listed as no step count.

    Found by behaviour, not by name (:func:`_followers`): on each rollout (zero action, noisy, a drawn stand), the
    attributes that follow the step count at both its steps 5 and 30. Otherwise scoring would leave the attribute
    where it is, and a reward reading it would hide a step gate from check 2.
    """
    env = _env(model_id, stage)
    by_run: dict[str, list[set[str]]] = {}
    for snapshot in _snapshots(env, 0):
        if snapshot.step in (5, 30):
            by_run.setdefault(snapshot.run, []).append(_followers(snapshot))
    assert any(len(found) == 2 for found in by_run.values()), f"{model_id} {stage}: every rollout ended before step 30"
    followers = set().union(*(found[0] & found[1] for found in by_run.values() if len(found) == 2))
    unmoved = sorted(followers - {*_STEP_TAGS, *_COMMAND_CLOCK_PATHS, *_NOT_STEP_COUNTS})
    assert not unmoved, (
        f"{model_id} {stage}: {unmoved} follow the step count but scoring does not move them. Add a step tag to "
        "_STEP_TAGS (or a clock to _retag), list what no reward term reads in _NOT_STEP_COUNTS, or declare the gate "
        "it times"
    )


@pytest.mark.parametrize(("model_id", "stage"), _allowlisted(), ids=lambda value: str(value))
def test_the_guard_sees_each_allowlisted_gate_when_undeclared(
    model_id: ModelId, stage: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The guard's own power: with the stage's declaration removed, its gates fail check 2 or 3."""
    env = _env(model_id, stage)
    monkeypatch.setattr(type(env), "reward_step_gates", lambda self: ())
    with pytest.raises(AssertionError, match="step count|step-dependent memory"):
        _check_step_free(model_id, stage, env)


@pytest.mark.parametrize(
    "stage", [entry.id for entry in load_stage_manifest(ModelId("velociraptor_mongoliensis", "anatomical")).stages]
)
def test_the_velociraptor_mongoliensis_snapshots_see_its_settle_charge(stage: str) -> None:
    """Some snapshot is charged differently at the Velociraptor's last settle step than one step later.

    The settle and episode charges differ only on a landing whose peak floor force lies between the settle threshold
    and the episode threshold plus the excess cap. A retune that leaves no snapshot there would blind check 2 to the
    gate, so a stage that charges the settle threshold must keep one.
    """
    env = _env(ModelId("velociraptor_mongoliensis", "anatomical"), stage)
    if env.floor_impact_settle_threshold_bw is None or not env._reward_weight_in_use("floor_impact_weight"):
        return
    settle = last_gated_step(env.reward_step_gates())
    charges = []
    for snapshot in _snapshots(env, settle):
        inside, after = (_score(snapshot, step).info.get("reward_floor_impact") for step in (settle, settle + 1))
        if not _same(inside, after):
            return
        charges.append((snapshot.label, inside))
    pytest.fail(f"no snapshot's floor impact is charged differently at step {settle} and {settle + 1}: {charges}")


def test_the_memory_check_sees_the_settled_latch(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep the pre-MST-1 Hold recipe as a positive control for the step-200 latch and step-gate guard."""
    model_id = ModelId("tyrannosaurus_rex", "anatomical")
    env = build_env(
        model_id, "hold", stance_terms_gate="settle", stance_width_weight=0.1, stance_width_reference="settled"
    )
    try:
        snapshot = next(iter(_snapshots(env, 0)))
        before = _score(snapshot, 199, memory=True).memory
        at = _score(snapshot, 200, memory=True).memory
        assert before["_stance_width_target"] != at["_stance_width_target"]
        monkeypatch.setattr(type(env), "reward_step_gates", lambda self: ())
        with pytest.raises(AssertionError, match="step count|step-dependent memory"):
            _check_step_free(model_id, "legacy hold", env)
    finally:
        env.close()


#: Screen MST-1's arms on the T. rex hold (decision D-D83 (5)): the lean, stagger and CoP band terms paid from
#: step 1 (stance_terms_gate "state"), with the width term dropped (M) or centred on the home keyframe at
#: reset noise 0.01 (M') or 0.05 (M''). M's reference is moot at weight 0. "keyframe" avoids writing its target
#: at step 200, which check 3 would see. M is now the committed Hold, tested without overrides.
_MST1_ARMS = {
    "M": {},
    "M-prime": {"stance_width_weight": 0.1, "reset_noise_scale": 0.01},
    "M-double-prime": {"stance_width_weight": 0.1},
}


@pytest.mark.parametrize("arm", sorted(_MST1_ARMS))
def test_the_step_free_stance_arms_declare_no_gate_and_need_none(arm: str) -> None:
    model_id = ModelId("tyrannosaurus_rex", "anatomical")
    key = (str(model_id), f"hold MST-1 {arm}")
    if key not in _ENVS:
        _ENVS[key] = build_env(model_id, "hold", **_MST1_ARMS[arm])
    env = _ENVS[key]
    assert env.reward_step_gates() == ()
    assert _check_step_free(model_id, f"hold (MST-1 arm {arm})", env), f"MST-1 arm {arm}: no state was scored"


@pytest.mark.parametrize("arm", sorted(_MST1_ARMS))
def test_mst1_keeps_the_stock_critic_even_with_the_notebook_switch_on(arm: str) -> None:
    from environments.shared.config import load_all_stages
    from environments.shared.critic_phase import read_critic_phase
    from environments.shared.species_registry import get_species_config
    from notebook_support.sb3.curriculum import apply_critic_phase_switch

    model_id = ModelId("tyrannosaurus_rex", "anatomical")
    chain = load_stage_manifest(model_id).chain_for("hold")
    configs = load_all_stages(model_id)
    hold = configs[chain[0].reference]
    hold["env_kwargs"].update(_MST1_ARMS[arm])
    assert apply_critic_phase_switch(chain, configs, get_species_config(model_id).env_class) == []
    assert not read_critic_phase(hold["ppo_kwargs"])


@pytest.mark.parametrize(
    ("model_id", "behavior", "expected"),
    [
        (ModelId("tyrannosaurus_rex", "anatomical"), "recover", ["recover"]),
        (ModelId("tyrannosaurus_rex", "anatomical"), "follow_direction", ["locomote", "follow_direction"]),
        (ModelId("velociraptor_mongoliensis", "anatomical"), "hold", ["hold"]),
        (ModelId("brachiosaurus_altithorax", "anatomical"), "follow_direction", []),
        (ModelId("triceratops_horridus", "robot"), "hold", []),
    ],
    ids=str,
)
def test_the_notebook_switch_reaches_only_nodes_with_step_gates(
    model_id: ModelId, behavior: str, expected: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    """CRITIC_PHASE = True sets [ppo] critic_phase on the gated nodes of the chain and leaves the rest stock (D-D83)."""
    from environments.shared.config import load_all_stages
    from environments.shared.species_registry import get_species_config
    from notebook_support.sb3.curriculum import apply_critic_phase_switch

    manifest = load_stage_manifest(model_id)
    chain = manifest.chain_for(manifest.resolve_behavior(behavior).id)
    configs = load_all_stages(model_id)
    assert apply_critic_phase_switch(chain, configs, get_species_config(model_id).env_class) == expected
    for node in chain:
        assert configs[node.reference].get("ppo_kwargs", {}).get("critic_phase", False) is (node.id in expected)
    out = capsys.readouterr().out
    assert ("Critic phase on:" in out) is bool(expected)
    assert ("Critic phase not applied to" in out) is (len(expected) < len(chain))
