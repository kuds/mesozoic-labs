"""Golden rollouts of every command-free stage: each hold and recover stage (BEHAVIOR_RECIPES_PLAN §4.6).

The live locomote stage (decision D-D62) turns every model's locomote stage into a
live-command stage and adds code that runs while the command is exactly zero
(a stand block of hold-like reward terms, idle penalties gated off), a
forward reference along the commanded heading, an Allosaurus course along it
and new reward kwargs.  Under ``command_mode = "none"`` the command is exactly
zero too, so each of those changes has to stay out of a command-free stage by
construction, and none of them may move a hold or a recover stage.  This module
makes that claim executable: it rolls each model's hold stage, and its recover stage
where the stage manifest declares one, out of the committed stage config, and
the fixture it writes (``fixtures/none_stage_rollout_golden.json``), captured
on the tree of decision D-D61 before the live locomote stage changed anything, is
replayed by ``test_none_stage_rollout_golden.py``.

Land diagnostics revision 2 has its own fixture for the same inputs. Each
rollout records two views, hashing the live step info exactly as emitted
and reconstructing the old measurements from that step for the historical
digest. Both views use the same resets, rewards, flags and observations.
The tests also compare the two sets of non-info digests directly.

Per stage (:data:`DIAGNOSTICS_SPECS`), per seed in :data:`SEEDS` and per action
kind in :data:`ACTION_KINDS` (``zero``: the zero action; ``random``: a fixed
uniform sequence in +-:data:`ACTION_AMPLITUDE`, drawn as float32 from
``default_rng([ACTION_SEED, seed])``), one rollout of :data:`STEPS` steps on
an env built fresh by ``config.build_env`` (the committed stage with
``CAPTURE_OVERRIDES`` restoring settings changed since the capture): a seeded
``reset(seed=seed)``, then every step, with an unseeded ``reset()`` after each
episode that terminates or truncates before the last step, as a training
worker's vector env resets.  Each step's record is the reward, both flags, the
step ``info`` (its key order and every value with its type) and the sha256 of
the observation's float64 bytes with its dtype and shape; each reset's record
is the observation the same way, the reset ``info``, the exact ``qpos`` and
``qvel``, the generator state and the push schedule.  The fixture stores, per
rollout:

* ``rollout_sha256``: one digest of every reset and step record, in order;
* ``component_sha256``: one digest per component (:data:`COMPONENTS`) of every
  record in order, so a mismatch names what moved (a reward term, a flag, an
  info value, the observation or a reset);
* ``block_sha256``: per :data:`BLOCK_STEPS` steps, the first
  :data:`~environments.shared.tests.pilot_rollout_golden.STEP_DIGEST_HEX` hex
  digits of a digest of that block's records (a reset belongs to the block of
  the step after it), so a mismatch names where;
* ``episodes`` and ``reward_sum``: each episode's first step, length and how
  it ended (``terminated``, ``truncated``, or ``running`` at the last step),
  and the ``math.fsum`` of the rewards, readable;
* ``portable``: the first :data:`PORTABLE_STEPS` steps, one row each: the
  reward, both flags, the first 16 hex digits of a digest of the info's key
  order, and every info value in that order (the capture's ``info_keys``, the
  first step's, name the columns).

Storing 72 rollouts of 300 full step records would take megabytes. The
digests pin every value exactly.
Every digest hashes each value with its type (``pilot_rollout_golden.typed``),
so a change of type without a change of value shows.  The stage's
``task_sha256`` and ``command_mode`` are recorded beside its rollouts.

The digests are exact in their recorded numerics environment. The tests
also check all historical digests in the revision 2 capture environment,
where they reproduced exactly. Other machines skip the digest comparison.
The ``portable`` rows use the pilot golden's tolerance wherever the MuJoCo
release and numpy's major version match (``portable_environment``).

Check live diagnostics or write a new capture. Recover stages introduced
after revision 2 have no historical rollouts and use their own fixture::

    PYTHONPATH=. python environments/shared/tests/none_stage_rollout_golden.py --diagnostics
    PYTHONPATH=. python environments/shared/tests/none_stage_rollout_golden.py --diagnostics --write
    PYTHONPATH=. python environments/shared/tests/none_stage_rollout_golden.py --recover --write

The revision 2 capture used this helper outside a clean checkout of
cb57125. To reproduce it, start in that checkout and supply the absolute
path to this helper from the newer tree::

    PYTHONPATH=. python /path/to/none_stage_rollout_golden.py --diagnostics --write --out /tmp/diagnostics.json

Check the historical D-D61 tree (the default) or capture it::

    PYTHONPATH=. python environments/shared/tests/none_stage_rollout_golden.py
    PYTHONPATH=. python environments/shared/tests/none_stage_rollout_golden.py --write

A capture belongs only to a change that moves a command-free stage on
purpose.  The fixture records the commit it was taken on and every tracked
file that differed from that commit when it was taken (none, for a capture of
a committed tree).

A model added after decision D-D62 does not exist on the tree the first
fixture was captured on, so its command-free stages are captured into a
second fixture (``fixtures/none_stage_rollout_golden_added.json``,
:data:`ADDED_CAPTURE_SPECS`) by ``--added``, which the first leaves as it
was: recapturing the first would lose its point as a pin taken before the
live locomote stage.  The second is captured on the tree of the change that last
moved one of its stages on purpose (first the change that adds the model;
most recently the 15.5 kg revision of the robot), which cannot name its own commit: its ``source_commit`` is that
change's parent and its ``source_modified_files`` the files the change adds
or modifies at capture (each new file at least intent-to-added, ``git add
-N``, since untracked files are not listed), the fixture itself excepted::

    PYTHONPATH=. python environments/shared/tests/none_stage_rollout_golden.py --added
    PYTHONPATH=. python environments/shared/tests/none_stage_rollout_golden.py --added --write

The full-size Triceratops was first captured on its original training plant:
Hold in ``fixtures/none_stage_rollout_golden_triceratops_anatomical.json`` and
in the diagnostics fixture, Recover with the other Recover stages. Those
captures stay as records of that plant. The plant built to the checked
proportions (physics r2, note 32) replays both stages from a fixture of its own::

    PYTHONPATH=. python environments/shared/tests/none_stage_rollout_golden.py --triceratops-horridus --write

A stage of the first fixture whose plant later moved on purpose keeps its
capture there, as the record of the D-D61 tree, and is replayed from a fixture
of its own (:data:`SUPERSEDED_CAPTURE_SPECS`), captured on the tree of the
change that moved it on the second fixture's rules.  The first is the
Allosaurus hold stage, whose physics r3 (``configs/plant_versions.toml`` note
28) stands it on position servos::

    PYTHONPATH=. python environments/shared/tests/none_stage_rollout_golden.py --allosaurus
    PYTHONPATH=. python environments/shared/tests/none_stage_rollout_golden.py --allosaurus --write

The 100 Hz anatomical Compsognathus supersedes both its earlier Hold and
Recover captures, preserving the 50 Hz records in their original files::

    PYTHONPATH=. python environments/shared/tests/none_stage_rollout_golden.py --compsognathus-longipes --write

So does the T. rex built to an adult's proportions (physics r13, note 30)::

    PYTHONPATH=. python environments/shared/tests/none_stage_rollout_golden.py --tyrannosaurus-rex --write

And the Velociraptor built to an adult's proportions (physics r7, note 31)::

    PYTHONPATH=. python environments/shared/tests/none_stage_rollout_golden.py --velociraptor-mongoliensis --write
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np

from environments.shared.model_id import ModelId
from environments.shared.stance_diagnostics import LAND_DIAGNOSTICS_REVISION, derive_stance_info
from environments.shared.tests.pilot_rollout_golden import (
    PORTABLE_ABS_TOL,
    PORTABLE_REL_TOL,
    STEP_DIGEST_HEX,
    captured_step_info,
    dumps,
    numerics_environment,
    plain,
    portable_environment,
    restore_captured_support,
    rollout_task_sha256,
    typed,
)

FIXTURE_SCHEMA = "mesozoic.none-stage-rollout-golden/v1"
FIXTURE_PATH = Path(__file__).resolve().parent / "fixtures" / "none_stage_rollout_golden.json"
DIAGNOSTICS_SCHEMA = "mesozoic.none-stage-rollout-golden/v2"
DIAGNOSTICS_PATH = FIXTURE_PATH.with_name("none_stage_rollout_golden_diagnostics.json")
RECOVER_PATH = FIXTURE_PATH.with_name("none_stage_rollout_golden_recover.json")
TRICERATOPS_FIXTURE_PATH = FIXTURE_PATH.with_name("none_stage_rollout_golden_triceratops_anatomical.json")
#: The second fixture: the command-free stages of the models added after decision D-D62.
ADDED_FIXTURE_PATH = Path(__file__).resolve().parent / "fixtures" / "none_stage_rollout_golden_added.json"

#: A training seed and the first two certification-panel seeds.
SEEDS: tuple[int, ...] = (42, 3042, 3043)
STEPS = 300
ACTION_KINDS: tuple[str, ...] = ("zero", "random")
ACTION_SEED = 20261124
#: Half the action range: the small bipeds fall several times in 300 steps and the quadrupeds stay up, so both the
#: termination and reset path and the long-episode reward terms are covered.
ACTION_AMPLITUDE = 0.5
BLOCK_STEPS = 25
#: Steps per rollout in the ``portable`` rows.
PORTABLE_STEPS = 2
#: The columns every ``portable`` row starts with; the info values follow, in the row's info key order.
PORTABLE_PREFIX: tuple[str, ...] = ("reward", "terminated", "truncated", "info_keys_sha256")
#: The record components ``component_sha256`` digests separately.
COMPONENTS: tuple[str, ...] = ("reward", "flags", "info", "observation", "reset")

#: Settings a stage had at its capture and has changed since, by (model, stage): replay restores them for both the
#: rollout and its task digest, which keeps the recorded evidence frozen. No stage needs one now. The Velociraptor
#: Hold had three, for its settling impact threshold and its leg home-pose term, until its plant moved to physics r7
#: and the stage got a capture of its own.
CAPTURE_OVERRIDES: dict[tuple[ModelId, str], dict[str, float | str | None]] = {}

#: Every command-free stage of the manifest: each model's hold stage, and its recover stage where one is declared.
CAPTURE_SPECS: tuple[tuple[ModelId, str], ...] = (
    (ModelId("velociraptor_mongoliensis", "anatomical"), "hold"),
    (ModelId("tyrannosaurus_rex", "anatomical"), "hold"),
    (ModelId("tyrannosaurus_rex", "anatomical"), "recover"),
    (ModelId("brachiosaurus_altithorax", "anatomical"), "hold"),
    (ModelId("dibothrosuchus_elaphros", "anatomical"), "hold"),
    (ModelId("compsognathus_longipes", "anatomical"), "hold"),
    (ModelId("compsognathus_longipes", "anatomical"), "recover"),
    (ModelId("compsognathus_longipes", "robot"), "hold"),
    (ModelId("compsognathus_longipes", "robot"), "recover"),
    (ModelId("allosaurus_fragilis", "anatomical"), "hold"),
)
#: Every command-free stage of the models added after decision D-D62, captured into :data:`ADDED_FIXTURE_PATH`:
#: the 60 cm Triceratops robot's hold stage (its design record, §8.9).
ADDED_CAPTURE_SPECS: tuple[tuple[ModelId, str], ...] = ((ModelId("triceratops_horridus", "robot"), "hold"),)
#: The full-size Triceratops hold stage on its first training plant (physics r1), a record that nothing replays now.
TRICERATOPS_CAPTURE_SPECS = ((ModelId("triceratops_horridus", "anatomical"), "hold"),)
#: The Allosaurus hold stage on its physics r3 plant (position servos, plant_versions note 28), captured into
#: :data:`ALLOSAURUS_FIXTURE_PATH` on the tree of the change that moved it.
ALLOSAURUS_FIXTURE_PATH = FIXTURE_PATH.with_name("none_stage_rollout_golden_allosaurus_anatomical.json")
ALLOSAURUS_CAPTURE_SPECS: tuple[tuple[ModelId, str], ...] = ((ModelId("allosaurus_fragilis", "anatomical"), "hold"),)
# Diagnostics revision 2 included the replacement Allosaurus, but still ran Compsognathus at 50 Hz.
DIAGNOSTICS_SPECS = (
    *(spec for spec in CAPTURE_SPECS if spec not in ALLOSAURUS_CAPTURE_SPECS),
    *ADDED_CAPTURE_SPECS,
    *TRICERATOPS_CAPTURE_SPECS,
    *ALLOSAURUS_CAPTURE_SPECS,
)
# The r9 control rate postdates both D-D61 and diagnostics revision 2.
COMPSOGNATHUS_LONGIPES_PATH = FIXTURE_PATH.with_name("none_stage_rollout_golden_compsognathus_longipes_anatomical.json")
COMPSOGNATHUS_LONGIPES_SPECS = tuple(
    (ModelId("compsognathus_longipes", "anatomical"), stage) for stage in ("hold", "recover")
)
#: The T. rex hold and recover stages on its physics r13 plant (plant_versions note 30).
TYRANNOSAURUS_REX_PATH = FIXTURE_PATH.with_name("none_stage_rollout_golden_tyrannosaurus_rex_anatomical.json")
TYRANNOSAURUS_REX_SPECS = tuple((ModelId("tyrannosaurus_rex", "anatomical"), stage) for stage in ("hold", "recover"))
#: The Velociraptor hold and recover stages on its physics r7 plant (plant_versions note 31).
VELOCIRAPTOR_MONGOLIENSIS_PATH = FIXTURE_PATH.with_name(
    "none_stage_rollout_golden_velociraptor_mongoliensis_anatomical.json"
)
VELOCIRAPTOR_MONGOLIENSIS_SPECS = tuple(
    (ModelId("velociraptor_mongoliensis", "anatomical"), stage) for stage in ("hold", "recover")
)
#: The full-size Triceratops hold and recover stages on its physics r2 plant (plant_versions note 32).
TRICERATOPS_HORRIDUS_PATH = FIXTURE_PATH.with_name("none_stage_rollout_golden_triceratops_horridus_anatomical.json")
TRICERATOPS_HORRIDUS_SPECS = tuple(
    (ModelId("triceratops_horridus", "anatomical"), stage) for stage in ("hold", "recover")
)
SUPERSEDED_CAPTURE_SPECS = (
    *ALLOSAURUS_CAPTURE_SPECS,
    *COMPSOGNATHUS_LONGIPES_SPECS,
    *TYRANNOSAURUS_REX_SPECS,
    *VELOCIRAPTOR_MONGOLIENSIS_SPECS,
)
REPLAYED_CAPTURE_SPECS = tuple(spec for spec in CAPTURE_SPECS if spec not in SUPERSEDED_CAPTURE_SPECS)
REPLAYED_DIAGNOSTICS_SPECS = tuple(
    spec
    for spec in DIAGNOSTICS_SPECS
    if spec
    not in (
        *COMPSOGNATHUS_LONGIPES_SPECS,
        *TYRANNOSAURUS_REX_SPECS,
        *VELOCIRAPTOR_MONGOLIENSIS_SPECS,
        *TRICERATOPS_HORRIDUS_SPECS,
    )
)
RECOVER_SPECS = (
    (ModelId("allosaurus_fragilis", "anatomical"), "recover"),
    (ModelId("brachiosaurus_altithorax", "anatomical"), "recover"),
    (ModelId("dibothrosuchus_elaphros", "anatomical"), "recover"),
    (ModelId("triceratops_horridus", "anatomical"), "recover"),
    (ModelId("triceratops_horridus", "robot"), "recover"),
    (ModelId("velociraptor_mongoliensis", "anatomical"), "recover"),
)
REPLAYED_RECOVER_SPECS = tuple(
    spec for spec in RECOVER_SPECS if spec not in (*VELOCIRAPTOR_MONGOLIENSIS_SPECS, *TRICERATOPS_HORRIDUS_SPECS)
)


def capture_id(model_id: ModelId, stage: str) -> str:
    """A test id for one capture (the fixture itself nests ``[species][embodiment][stage]``)."""
    return f"{model_id.species}-{model_id.embodiment}-{stage}"


def _json(value: Any) -> str:
    return json.dumps(value, separators=(",", ":"), allow_nan=False)


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def observation_record(observation: Any) -> list[Any]:
    """The observation's dtype, shape and the sha256 of its float64 bytes."""
    array = np.asarray(observation)
    as_float64 = np.ascontiguousarray(array, dtype=np.float64)
    return [array.dtype.str, list(array.shape), hashlib.sha256(as_float64.tobytes()).hexdigest()]


def _reset_record(env: Any, observation: Any, info: dict[str, Any]) -> list[Any]:
    starts = getattr(env, "_push_schedule_starts", None)
    directions = getattr(env, "_push_schedule_directions", None)
    state = {
        "info": [list(info), typed(info)],
        "qpos": typed(np.array(env.data.qpos, dtype=np.float64)),
        "qvel": typed(np.array(env.data.qvel, dtype=np.float64)),
        "rng_state": typed(env.np_random.bit_generator.state),
        "push_schedule_starts": typed(None if starts is None else np.array(starts)),
        "push_schedule_directions": typed(None if directions is None else np.array(directions)),
    }
    return [observation_record(observation), state]


def _step_parts(reward: Any, terminated: Any, truncated: Any, info: dict[str, Any], observation: Any) -> dict:
    return {
        "reward": typed(reward),
        "flags": [typed(terminated), typed(truncated)],
        "info": [list(info), typed(info)],
        "observation": observation_record(observation),
    }


def portable_row(reward: Any, terminated: Any, truncated: Any, info: dict[str, Any]) -> list[Any]:
    """One ``portable`` row: :data:`PORTABLE_PREFIX`, then every info value in the info's key order."""
    keys = _sha256(json.dumps(list(info)))[:STEP_DIGEST_HEX]
    return [plain(reward), plain(terminated), plain(truncated), keys, *(plain(value) for value in info.values())]


def _actions(kind: str, seed: int, shape: tuple[int, ...]) -> np.ndarray:
    if kind == "zero":
        return np.zeros((STEPS, *shape), dtype=np.float32)
    if kind == "random":
        generator = np.random.default_rng([ACTION_SEED, seed])
        return generator.uniform(-ACTION_AMPLITUDE, ACTION_AMPLITUDE, size=(STEPS, *shape)).astype(np.float32)
    raise ValueError(f"unknown action kind {kind!r}; expected one of {ACTION_KINDS}")


# Only these fields were introduced with land diagnostics revision 2. Keep
# any unexpected field in the v1 replay so that it also trips the old digest.
_NEW_FIELDS = {
    "root_gyro_z_rad_s",
    "root_abs_gyro_z_rad_s",
    "root_gyro_norm_rad_s",
    "land_diagnostics_revision",
    "touch_min_window_s",
    "touch_min_substeps",
    "xy_displacement_m",
    "control_dt_s",
    "action_dim",
    "clipped_action_abs_mean",
    "filtered_action_abs_mean",
    "clipped_action_delta",
    "filtered_action_delta",
    "touch_reward_threshold_n",
    "touch_reward_sum_feet_n",
    "touch_reward_max_foot_n",
    "touch_reward_r_foot_contact_duty",
    "touch_reward_l_foot_contact_duty",
    "touch_reward_bilateral_support_duty",
    "touch_reward_single_support_duty",
    "touch_reward_unsupported_duty",
    "course_eligible",
}


def _historical_info(model_id: ModelId, env: Any, info: dict[str, Any], ended: bool) -> dict[str, Any]:
    """Read the pre-revision measurements from the same step, without changing live info."""
    old = {key: value for key, value in info.items() if key not in _NEW_FIELDS}
    if model_id.species == "compsognathus_longipes":
        # The old channels measured integrated qvel and unsigned local Z.
        old["pelvis_angular_vel"] = float(np.linalg.norm(env.data.qvel[3:6]))
        old["pelvis_yaw_vel"] = float(abs(env.data.qvel[5]))
    elif model_id.species == "allosaurus_fragilis":
        # This hold had no gyro channels. Its duties and load fractions used
        # the reward touch threshold, and even a course-free fall had a flag.
        del old["pelvis_angular_vel"], old["pelvis_yaw_vel"]
        old.update(derive_stance_info(old, contact_threshold=info["touch_reward_threshold_n"]))
        if ended:
            old["is_success"] = bool(info.get("success", False))
    return captured_step_info(old)


class Captures(NamedTuple):
    """Two views of one simulation. Only the historical view translates step info."""

    historical: dict[str, Any]
    current: dict[str, Any]


class _Digests:
    """The rolling digests and portable rows for one version of step info."""

    def __init__(self) -> None:
        self.components = {name: hashlib.sha256() for name in COMPONENTS}
        self.whole = hashlib.sha256()
        self.blocks = [hashlib.sha256() for _ in range(math.ceil(STEPS / BLOCK_STEPS))]
        self.portable: list[list[Any]] = []
        self.info_keys: list[str] = []

    def record(self, name: str, part: Any, step: int) -> None:
        self.components[name].update(_json([step, part]).encode("utf-8") + b"\n")
        payload = _json([name, step, part]).encode("utf-8") + b"\n"
        self.whole.update(payload)
        self.blocks[step // BLOCK_STEPS].update(payload)


def rollout(model_id: ModelId, stage: str, seed: int, kind: str, *, recorded_task: str | None = None) -> Captures:
    """Hash both versions of each step before the next step can change the state."""
    from environments.shared.config import build_env

    env = build_env(model_id, stage, **CAPTURE_OVERRIDES.get((model_id, stage), {}))
    try:
        restore_captured_support(env, recorded_task)
        actions = _actions(kind, seed, tuple(env.action_space.shape))
        historical, current = _Digests(), _Digests()

        def reset(step: int) -> None:
            observation, info = env.reset(seed=int(seed)) if step == 0 else env.reset()
            part = _reset_record(env, observation, info)
            historical.record("reset", part, step)
            current.record("reset", part, step)

        reset(0)
        rewards: list[float] = []
        episodes: list[dict[str, Any]] = []
        start = 0
        for step in range(STEPS):
            observation, reward, terminated, truncated, info = env.step(actions[step])
            old = _historical_info(model_id, env, info, terminated or truncated)
            for digests, row in ((historical, old), (current, info)):
                if step == 0:
                    digests.info_keys = list(row)
                for name, part in _step_parts(reward, terminated, truncated, row, observation).items():
                    digests.record(name, part, step)
                if step < PORTABLE_STEPS:
                    digests.portable.append(portable_row(reward, terminated, truncated, row))
            rewards.append(float(reward))
            if terminated or truncated:
                ended_by = "terminated" if terminated else "truncated"
                episodes.append({"start_step": start, "length": step + 1 - start, "ended_by": ended_by})
                start = step + 1
                if step + 1 < STEPS:
                    reset(step + 1)
        if start < STEPS:
            episodes.append({"start_step": start, "length": STEPS - start, "ended_by": "running"})

        def finish(digests: _Digests) -> dict[str, Any]:
            return {
                "seed": int(seed),
                "action": kind,
                "rollout_sha256": digests.whole.hexdigest(),
                "component_sha256": {name: digests.components[name].hexdigest() for name in COMPONENTS},
                "block_sha256": [block.hexdigest()[:STEP_DIGEST_HEX] for block in digests.blocks],
                "episodes": episodes,
                "reward_sum": math.fsum(rewards),
                "portable": digests.portable,
                "info_keys": digests.info_keys,
                "command_mode": str(env.command_mode),
            }

        return Captures(finish(historical), finish(current))
    finally:
        env.close()


def capture(model_id: ModelId, stage: str, *, recorded_task: str | None = None) -> Captures:
    """One stage's task digest, command mode, first-step info keys and all rollouts in both schemas."""
    from environments.shared.config import load_stage_config
    from environments.shared.task_fingerprint import stage_task_fingerprint

    kwargs = load_stage_config(model_id, stage)["env_kwargs"] | CAPTURE_OVERRIDES.get((model_id, stage), {})
    task = rollout_task_sha256(stage_task_fingerprint(model_id, stage, env_kwargs=kwargs), recorded_task)
    records = {
        (kind, seed): rollout(model_id, stage, seed, kind, recorded_task=recorded_task)
        for kind in ACTION_KINDS
        for seed in SEEDS
    }

    def collect(*, current: bool) -> dict[str, Any]:
        rollouts: dict[str, dict[str, Any]] = {}
        info_keys: list[str] | None = None
        command_modes = set()
        for (kind, seed), pair in records.items():
            record = pair.current if current else pair.historical
            keys = record.pop("info_keys")
            command_modes.add(record.pop("command_mode"))
            if info_keys is None:
                info_keys = keys
            rollouts.setdefault(kind, {})[str(seed)] = record
        (command_mode,) = command_modes
        return {
            **model_id.record(),
            "stage": stage,
            "command_mode": command_mode,
            "task_sha256": task,
            "info_keys": info_keys,
            "rollouts": rollouts,
        }

    return Captures(collect(current=False), collect(current=True))


def stored_capture(fixture: dict[str, Any], model_id: ModelId, stage: str) -> dict[str, Any] | None:
    """The fixture's capture of (*model_id*, *stage*), or ``None``."""
    captures = fixture.get("captures", {})
    found = captures.get(model_id.species, {}).get(model_id.embodiment, {}).get(stage)
    return found if isinstance(found, dict) else None


def exact_differences(expected: dict[str, Any], actual: dict[str, Any]) -> list[str]:
    """Every field of *actual* that is not byte-for-byte *expected*'s, naming the component and block of a rollout."""
    differences = [
        f"{key}: {actual.get(key)!r} != {expected.get(key)!r}"
        for key in ("species", "embodiment", "stage", "command_mode", "task_sha256", "info_keys")
        if actual.get(key) != expected.get(key)
    ]
    for kind in sorted(set(expected.get("rollouts", {})) | set(actual.get("rollouts", {}))):
        want_kind, got_kind = expected.get("rollouts", {}).get(kind, {}), actual.get("rollouts", {}).get(kind, {})
        for seed in sorted(set(want_kind) | set(got_kind)):
            want, got = want_kind.get(seed), got_kind.get(seed)
            where = f"{kind} seed {seed}"
            if want is None or got is None:
                differences.append(f"{where}: {'not in the fixture' if want is None else 'not captured'}")
                continue
            if got == want:
                continue
            moved = [name for name in COMPONENTS if got["component_sha256"].get(name) != want["component_sha256"][name]]
            blocks = [
                index for index, pair in enumerate(zip(got["block_sha256"], want["block_sha256"])) if len(set(pair)) > 1
            ]
            if blocks:
                first = blocks[0] * BLOCK_STEPS
                at = f"first in block {blocks[0]} (steps {first}-{min(first + BLOCK_STEPS, STEPS) - 1})"
            else:
                at = "in no block"
            differences.append(f"{where}: {', '.join(moved) or 'no digested component'} moved, {at}")
            if got["episodes"] != want["episodes"]:
                differences.append(f"{where}: episodes {got['episodes']} != {want['episodes']}")
            if got["reward_sum"] != want["reward_sum"]:
                differences.append(f"{where}: reward_sum {got['reward_sum']!r} != {want['reward_sum']!r}")
            for step, (want_row, got_row) in enumerate(zip(want["portable"], got["portable"])):
                if got_row != want_row:
                    differences.append(f"{where} step {step}: the portable row moved")
    return differences


def portable_differences(expected: dict[str, Any], actual: dict[str, Any]) -> list[str]:
    """Each portable row value of *actual* outside the tolerance (floats) or unequal (the rest) to *expected*'s.

    The task digest, command mode and info keys are compared exactly; a row whose info key order moved is reported
    once, without comparing its values.
    """
    differences = [
        f"{key}: {actual.get(key)!r} != {expected.get(key)!r}"
        for key in ("command_mode", "task_sha256", "info_keys")
        if actual.get(key) != expected.get(key)
    ]
    for kind, by_seed in expected.get("rollouts", {}).items():
        for seed, want in by_seed.items():
            got = actual.get("rollouts", {}).get(kind, {}).get(seed)
            where = f"{kind} seed {seed}"
            if got is None:
                differences.append(f"{where}: not captured")
                continue
            if len(got["portable"]) != len(want["portable"]):
                differences.append(f"{where}: {len(got['portable'])} portable rows, expected {len(want['portable'])}")
                continue
            for step, (want_row, got_row) in enumerate(zip(want["portable"], got["portable"])):
                found = row_differences(want_row, got_row, expected.get("info_keys"))
                differences.extend(f"{where} step {step}: {text}" for text in found)
    return differences


def row_differences(expected: list[Any], actual: list[Any], info_keys: list[str] | None = None) -> list[str]:
    """Each column of one ``portable`` row where *actual* leaves *expected*'s tolerance or exact value.

    *info_keys* names the info columns when the row has exactly that many (the capture's first-step keys).
    """
    keys_column = PORTABLE_PREFIX.index("info_keys_sha256")
    if len(actual) != len(expected) or actual[keys_column] != expected[keys_column]:
        return [f"the info key order moved ({len(actual)} columns, expected {len(expected)})"]
    names = list(PORTABLE_PREFIX)
    if info_keys is not None and len(info_keys) == len(expected) - len(names):
        names.extend(info_keys)
    differences = []
    for column, (want, got) in enumerate(zip(expected, actual)):
        name = names[column] if column < len(names) else f"info value {column - len(PORTABLE_PREFIX)}"
        if type(got) is not type(want):
            same = False
        elif isinstance(want, float):
            same = math.isclose(got, want, rel_tol=PORTABLE_REL_TOL, abs_tol=PORTABLE_ABS_TOL)
        else:
            same = got == want
        if not same:
            differences.append(f"{name}: {got!r} != {want!r}")
    return differences


def _git(*args: str) -> str:
    return subprocess.run(["git", *args], check=True, capture_output=True, text=True).stdout


def _source_commit() -> str:
    try:
        return _git("rev-parse", "--short=7", "HEAD").strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _modified_tracked_files(excluded: Path | None = None) -> list[str] | None:
    """Every tracked file that differs from ``HEAD`` (untracked files are not listed), but *excluded*: the fixture
    being written, which is never one of the files it was captured on, even once it is tracked.  ``None`` without
    git."""
    try:
        top = Path(_git("rev-parse", "--show-toplevel").strip()).resolve()
        files = [line for line in _git("diff", "--name-only", "HEAD").splitlines() if line]
    except (OSError, subprocess.CalledProcessError):
        return None
    skip = None
    if excluded is not None and excluded.resolve().is_relative_to(top):
        skip = excluded.resolve().relative_to(top).as_posix()
    return sorted(name for name in files if name != skip)


def build_fixture(
    *,
    source_commit: str | None = None,
    specs: tuple[tuple[ModelId, str], ...] = CAPTURE_SPECS,
    excluded: Path | None = None,
) -> dict[str, Any]:
    """The complete fixture document of *specs* (the first fixture's by default), to be written to *excluded*."""
    current = specs in (
        DIAGNOSTICS_SPECS,
        RECOVER_SPECS,
        COMPSOGNATHUS_LONGIPES_SPECS,
        TYRANNOSAURUS_REX_SPECS,
        VELOCIRAPTOR_MONGOLIENSIS_SPECS,
        TRICERATOPS_HORRIDUS_SPECS,
    )
    captures: dict[str, Any] = {}
    for model_id, stage in specs:
        pair = capture(model_id, stage)
        captures.setdefault(model_id.species, {}).setdefault(model_id.embodiment, {})[stage] = (
            pair.current if current else pair.historical
        )
    return {
        "schema": DIAGNOSTICS_SCHEMA if current else FIXTURE_SCHEMA,
        **({"land_diagnostics_revision": LAND_DIAGNOSTICS_REVISION} if current else {}),
        "source_commit": _source_commit() if source_commit is None else source_commit,
        "source_modified_files": _modified_tracked_files(excluded),
        "numerics_environment": numerics_environment(),
        "seeds": list(SEEDS),
        "steps": STEPS,
        "action_kinds": list(ACTION_KINDS),
        "action_seed": ACTION_SEED,
        "action_amplitude": ACTION_AMPLITUDE,
        "block_steps": BLOCK_STEPS,
        "portable_steps": PORTABLE_STEPS,
        "portable_prefix": list(PORTABLE_PREFIX),
        "components": list(COMPONENTS),
        "spec": [{**model_id.record(), "stage": stage} for model_id, stage in specs],
        "captures": captures,
    }


def load_fixture(path: Path = FIXTURE_PATH) -> dict[str, Any]:
    with path.open(encoding="utf-8") as stream:
        fixture: dict[str, Any] = json.load(stream)
    return fixture


def numerics_mismatch(fixture: dict[str, Any]) -> list[str]:
    """The numerics-environment keys in which this process differs from *fixture*'s (empty: the digests are exact)."""
    recorded, running = fixture["numerics_environment"], numerics_environment()
    return [key for key in sorted(set(recorded) | set(running)) if recorded.get(key) != running.get(key)]


def portable_mismatch(fixture: dict[str, Any]) -> list[str]:
    """The keys in which this process's portable environment differs from *fixture*'s (empty: the rows compare)."""
    recorded = portable_environment(fixture["numerics_environment"])
    running = portable_environment()
    return sorted(key for key in recorded if recorded[key] != running[key])


def check(fixture: dict[str, Any], specs: tuple[tuple[ModelId, str], ...] = REPLAYED_CAPTURE_SPECS) -> list[str]:
    """Every difference between the current tree's captures of *specs* and *fixture*'s, exact where the numerics
    match."""
    exact = not numerics_mismatch(fixture)
    if not exact and portable_mismatch(fixture):
        return [f"cannot compare here: the fixture's {portable_mismatch(fixture)} differ from this machine's"]
    differences = []
    for model_id, stage in specs:
        expected = stored_capture(fixture, model_id, stage)
        if expected is None:
            differences.append(f"{model_id} {stage}: not in the fixture")
            continue
        pair = capture(model_id, stage, recorded_task=expected["task_sha256"])
        actual = pair.current if fixture["schema"] == DIAGNOSTICS_SCHEMA else pair.historical
        found = exact_differences(expected, actual) if exact else portable_differences(expected, actual)
        differences.extend(f"{model_id} {stage}: {text}" for text in found)
    return differences


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--write", action="store_true", help="re-capture the fixture instead of checking it")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--diagnostics", action="store_true", help="original stages with revision 2 step info")
    selection.add_argument("--compsognathus-longipes", action="store_true", help="100 Hz anatomical Hold and Recover")
    selection.add_argument("--tyrannosaurus-rex", action="store_true", help="T. rex Hold and Recover on physics r13")
    selection.add_argument(
        "--velociraptor-mongoliensis", action="store_true", help="Velociraptor Hold and Recover on physics r7"
    )
    selection.add_argument("--recover", action="store_true", help="Recover stages added after diagnostics revision 2")
    selection.add_argument(
        "--triceratops-horridus", action="store_true", help="full-size Triceratops Hold and Recover on physics r2"
    )
    selection.add_argument(
        "--allosaurus", action="store_true", help="the Allosaurus hold fixture, captured on its physics r3 plant"
    )
    selection.add_argument(
        "--added", action="store_true", help="the second fixture, of the models added after decision D-D62"
    )
    parser.add_argument("--out", type=Path, default=None, help="the fixture to check or write")
    parser.add_argument("--source-commit", default=None, help="with --write: the commit to record instead of HEAD")
    args = parser.parse_args(argv)
    specs, default_path = CAPTURE_SPECS, FIXTURE_PATH
    if args.diagnostics:
        specs, default_path = DIAGNOSTICS_SPECS, DIAGNOSTICS_PATH
    elif args.compsognathus_longipes:
        specs, default_path = COMPSOGNATHUS_LONGIPES_SPECS, COMPSOGNATHUS_LONGIPES_PATH
    elif args.tyrannosaurus_rex:
        specs, default_path = TYRANNOSAURUS_REX_SPECS, TYRANNOSAURUS_REX_PATH
    elif args.velociraptor_mongoliensis:
        specs, default_path = VELOCIRAPTOR_MONGOLIENSIS_SPECS, VELOCIRAPTOR_MONGOLIENSIS_PATH
    elif args.recover:
        specs, default_path = RECOVER_SPECS, RECOVER_PATH
    elif args.added:
        specs, default_path = ADDED_CAPTURE_SPECS, ADDED_FIXTURE_PATH
    elif args.triceratops_horridus:
        specs, default_path = TRICERATOPS_HORRIDUS_SPECS, TRICERATOPS_HORRIDUS_PATH
    elif args.allosaurus:
        specs, default_path = ALLOSAURUS_CAPTURE_SPECS, ALLOSAURUS_FIXTURE_PATH
    out = args.out or default_path
    if args.write:
        fixture = build_fixture(source_commit=args.source_commit, specs=specs, excluded=out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(dumps(fixture) + "\n", encoding="utf-8")
        print(f"wrote {out} ({len(specs)} stages, {out.stat().st_size} bytes)")
        return 0
    fixture = load_fixture(out)
    mode = "exact" if not numerics_mismatch(fixture) else f"portable (numerics differ in {numerics_mismatch(fixture)})"
    if specs is CAPTURE_SPECS:
        specs = REPLAYED_CAPTURE_SPECS
    elif specs is DIAGNOSTICS_SPECS:
        specs = REPLAYED_DIAGNOSTICS_SPECS
    elif specs is RECOVER_SPECS:
        specs = REPLAYED_RECOVER_SPECS
    differences = check(fixture, specs)
    for line in differences:
        print(line)
    print(f"{out}: {len(differences)} difference(s), {mode} comparison of {len(specs)} stages")
    return 1 if differences else 0


if __name__ == "__main__":
    sys.exit(main())
