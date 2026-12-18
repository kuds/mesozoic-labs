"""Phase C interface pins (BEHAVIOR_RECIPES_PLAN §4.6, WS-C1): the SB3 / backend-neutral half.

The one Phase C interface revision appends a 3-dim body-relative command
segment to every species' observation.  These tests pin what that must and
must not have changed on the Gymnasium (SB3) side and in the backend-neutral
contract code:

* The **golden fixture** (``fixtures/phase_c_reset_golden.json``, captured at
  7db7f8e by ``reset_golden.py``) is replayed on the current tree.  Its
  ``reset`` half — qpos / qvel after ``reset(seed)``, the push-schedule
  starts and directions, and the generator state the reset leaves behind —
  is THE CONTRACT (decision D3: the seeded draw
  stream is unchanged; decision D-C2: the compsognathus recovery
  calibrations were restamped, not re-measured) and is compared exactly at
  6 decimals; so is its ``second_reset`` record (an unseeded ``reset()``
  after the trajectory, the way every later training episode starts), which
  catches a draw the hook consumed and discarded.  Its ``observation``
  record is a prefix contract (byte-inert except the trailing zeros).  Its
  ``trajectory`` half (qpos after each zero-action step) crosses the
  solver, so it is ADVISORY: ``assert_allclose(atol=1e-5)`` and skipped
  unless the running MuJoCo is the fixture's (amendment A4).  The trex
  captures were re-taken for trex physics r8 (plant_versions note 13) and
  again for r9 (note 16; the fixture's ``recaptures`` record): each time
  their reset halves were unchanged, which is what proves the revision drew
  nothing extra, and only their observation and trajectory halves moved, as
  dynamics edits must.  They and the anatomical compsognathus captures were
  re-taken once more for the heading-free observation (note 18: trex policy
  interface r14, compsognathus r4), an interface-only revision: the reset,
  second-reset and trajectory halves re-took byte-identical and only the
  observation half moved, and each record names the policy interface and
  observation schema it was taken under.  The trex captures were re-taken
  again for physics r10 (note 20, D-D44: the tail pitch springs preloaded):
  their reset halves were unchanged again, and only their observation and
  trajectory halves moved. The anatomical r3 feet change the deterministic floor-seating correction in
  root z. The sampled pose before that correction, reset RNG state and push schedules still reproduce.
  All four captures were re-taken for plant_versions note 24 (decision D-D59), which changed the draw
  stream on purpose: the prey/target draws and the height-jitter draw left the reset, so each reset
  half's qpos and qvel re-took equal at 6 decimals (the joint and velocity jitter are still the first
  draws) while its generator state, its push schedules and the unseeded second reset moved; the
  compsognathus trajectories re-took bit-identical (the prey removal moved no dynamics) and the T. rex
  ones moved by at most 1.1e-3 (physics r12 removed the 0.2 kg head_bite box).  The fixture pins the
  new stream from then on.
* The command hook itself is pinned directly: under ``command_mode =
  "none"`` it touches ``np_random`` not at all, and it runs after every
  reset draw (the push schedule included) and before ``_get_obs``.
* Every model's observation ends with three zeros under ``command_mode =
  "none"`` and matches the plant identity width; the segment is the last
  ``observation_segments`` entry on every model (decision D-C1), each one
  in :data:`MODEL_ENVS`, which a test checks names every model.
* ``command_mode = "none"`` is inert and deterministic.  Since Phase D
  (consolidation PR-9) the SB3 backend builds the direction controller for
  both live modes from ONE ``command_config`` (decision D-D2): seeded in the
  hook, advanced at the end of ``step()``; a setting a mode would ignore is
  refused at construction.  Since decision D-D60 the hook seeds it from the
  command stream (the reset seed, an episode index and
  ``COMMAND_STREAM_DOMAIN``), never from ``np_random``, so a live mode leaves
  every reset draw of this and every later episode as "none" draws it.
* The two command kwargs are carved out of the task fingerprint while the
  effective ``command_mode`` is ``"none"`` (amendment A1), and the
  ``command`` payload section is a live mode's controller manifest, passed
  exactly when the mode is live (amendment A9, as PR-9 carried it out).
* The recovery-calibration restamp tool is idempotent and refuses a physics
  change; the committed compsognathus calibrations load (decision D-C2).  Both
  were re-measured for plant_versions note 24 (decision D-D59), which moved the
  seeded push schedules, so neither recorded a restamp until decision D-D82
  (R2) restamped both, not re-measured, when the recover stage id moved their
  task digest; each profile is read off its measurement (the quiet posture,
  safe-set thresholds and push screen), and the restamp and identity-migration
  tests roll a committed profile back synthetically.

Nothing here imports stable_baselines3, torch or jax, so the module runs in
full in the shared legs of the test matrix (``.[test]`` only); the SB3 job
does not repeat it (CU-14a).
The plant-contract probe pin lives in ``test_plant_contract_phase_c.py``; its
SB3/MJX parity half left with the frozen MJX interface core
(configs/plant_versions.toml note 23).
"""

from __future__ import annotations

import copy
import gzip
import hashlib
import inspect
import json
import re
import shutil
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
import pytest

from environments.allosaurus_fragilis.anatomical.env import AllosaurusFragilisAnatomicalEnv
from environments.brachiosaurus_altithorax.anatomical.env import BrachiosaurusAltithoraxAnatomicalEnv
from environments.compsognathus_longipes.anatomical.env import CompsognathusLongipesAnatomicalEnv
from environments.compsognathus_longipes.robot.env import CompsognathusLongipesRobotEnv
from environments.dibothrosuchus_elaphros.anatomical.env import DibothrosuchusElaphrosAnatomicalEnv
from environments.shared.base_env import BaseDinoEnv
from environments.shared.command_frame import (
    COMMAND_COMPONENTS,
    COMMAND_ENV_KEYS,
    COMMAND_MODES,
    COMMAND_SEGMENT_NAME,
    COMMAND_STREAM_DOMAIN,
    COMMAND_WIDTH,
    RETIRED_COMMAND_ENV_KEYS,
)
from environments.shared.config import load_all_stages, load_stage_config, save_stage_config
from environments.shared.direction_commands import DirectionCommandConfig, DirectionCommandController, wrap_angle
from environments.shared.model_id import ModelId
from environments.shared.plant_contract import current_plant_identity, load_plant_versions
from environments.shared.plant_contract.digests import _canonical_float
from environments.shared.plant_contract.policy_layer import _policy_interface_payload
from environments.shared.species_names import model_ids
from environments.shared.species_registry import get_species_config
from environments.shared.stage_manifest import load_stage_manifest
from environments.shared.task_fingerprint import (
    TaskFingerprintError,
    compute_task_fingerprint,
    derive_stage_task_fingerprint,
    stage_command_manifest,
    stage_task_fingerprint,
)
from environments.shared.tests import reset_golden
from environments.triceratops_horridus.anatomical.env import TriceratopsHorridusAnatomicalEnv
from environments.triceratops_horridus.robot.env import TriceratopsHorridusRobotEnv
from environments.tyrannosaurus_rex.anatomical.env import TyrannosaurusRexAnatomicalEnv
from environments.velociraptor_mongoliensis.anatomical.env import VelociraptorMongoliensisAnatomicalEnv

TYRANNOSAURUS_REX = ModelId("tyrannosaurus_rex", "anatomical")
COMPSOGNATHUS_LONGIPES = ModelId("compsognathus_longipes", "anatomical")
COMPSOGNATHUS_LONGIPES_ROBOT = ModelId("compsognathus_longipes", "robot")
MODEL_ENVS = [
    pytest.param(env_class, model_id, id=f"{model_id.species}-{model_id.embodiment}")
    for env_class, model_id in (
        (AllosaurusFragilisAnatomicalEnv, ModelId("allosaurus_fragilis", "anatomical")),
        (VelociraptorMongoliensisAnatomicalEnv, ModelId("velociraptor_mongoliensis", "anatomical")),
        (TyrannosaurusRexAnatomicalEnv, TYRANNOSAURUS_REX),
        (BrachiosaurusAltithoraxAnatomicalEnv, ModelId("brachiosaurus_altithorax", "anatomical")),
        (DibothrosuchusElaphrosAnatomicalEnv, ModelId("dibothrosuchus_elaphros", "anatomical")),
        (CompsognathusLongipesAnatomicalEnv, COMPSOGNATHUS_LONGIPES),
        (CompsognathusLongipesRobotEnv, COMPSOGNATHUS_LONGIPES_ROBOT),
        (TriceratopsHorridusAnatomicalEnv, ModelId("triceratops_horridus", "anatomical")),
        (TriceratopsHorridusRobotEnv, ModelId("triceratops_horridus", "robot")),
    )
]

_FAKE_PLANT = {
    "physics_sha256": "sha256:aaaa",
    "policy_interface_sha256": "sha256:bbbb",
    "model_path": "environments/tyrannosaurus_rex/anatomical/assets/tyrannosaurus_rex_anatomical.xml",
}
_TYRANNOSAURUS_REX_ENV = {"alive_bonus": 1.0, "healthy_z_range": (0.70, 1.30), "max_episode_steps": 1000}
COMMAND_ENV_KEYS_SET = frozenset(COMMAND_ENV_KEYS)


# ---------------------------------------------------------------------------
# Golden fixture replay (decision D3 / D-C2, amendment A4)
# ---------------------------------------------------------------------------

GOLDEN = reset_golden.load_fixture()


def _flatten(records: dict[str, Any]) -> dict[tuple[ModelId, str], Any]:
    """``records[species][embodiment][stage]`` (the fixture's nesting) keyed by ``(model, stage)``."""
    return {
        (ModelId(species, embodiment), stage): record
        for species, embodiments in records.items()
        for embodiment, stages in embodiments.items()
        for stage, record in stages.items()
    }


CAPTURES = _flatten(GOLDEN["captures"])
RECAPTURES = _flatten(GOLDEN.get("recaptures", {}))
GOLDEN_KEYS = sorted(CAPTURES)
GOLDEN_IDS = [f"{model_id.species}-{model_id.embodiment}-{stage}" for model_id, stage in GOLDEN_KEYS]
_REPLAYS: dict[tuple[ModelId, str], dict[str, Any]] = {}


def _replay(key: tuple[ModelId, str]) -> dict[str, Any]:
    """Replay one capture on the current tree (cached: the fixture halves share it)."""
    if key not in _REPLAYS:
        golden = CAPTURES[key]
        assert (ModelId.from_record(golden), golden["stage"]) == key
        _REPLAYS[key] = reset_golden.capture(
            ModelId.from_record(golden),
            golden["stage"],
            [int(seed) for seed in golden["seeds"]],
            int(golden["steps"]),
        )
    return _REPLAYS[key]


def test_golden_fixture_records_its_provenance():
    assert GOLDEN["schema"] == reset_golden.FIXTURE_SCHEMA
    assert GOLDEN["source_commit"] == "7db7f8e"
    assert GOLDEN["quantization_decimals"] == reset_golden.QUANTIZATION_DECIMALS == 6
    assert re.fullmatch(r"\d+\.\d+\.\d+", GOLDEN["mujoco_version"])
    assert GOLDEN["platform"] and GOLDEN["numpy_version"]
    assert [
        (ModelId.from_record(entry), entry["stage"], tuple(entry["seeds"]), entry["steps"]) for entry in GOLDEN["spec"]
    ] == [(model_id, stage, tuple(seeds), steps) for model_id, stage, seeds, steps in reset_golden.DEFAULT_SPEC]
    assert set(GOLDEN_KEYS) == {(model_id, stage) for model_id, stage, _, _ in reset_golden.DEFAULT_SPEC}


#: Captures re-taken after 7db7f8e, each by a named plant revision of its model: the physics revision it was
#: re-taken on, and the policy interface and observation schema its observation half was taken under (the last
#: recapture, plant_versions note 18's heading-free observation, an interface-only revision).  Re-pinned 14, 14,
#: 4 -> 15, 15, 5 by the identity migration (plant_versions note 19, decision D-D33), which refreshed each
#: recapture's interface revision; no capture was re-taken.  The trex captures were re-taken on physics r10
#: (plant_versions note 20, decision D-D44). The revised anatomical feet and recovery dynamics are captured
#: on physics r3 / policy interface r6; the fixture records the measured deterministic root-height shift.
#: All four were re-taken for plant_versions note 24 (decision D-D59: the prey and height-jitter reset draws
#: removed, every model heading-free), the robot's for the first time.
RECAPTURED = {
    (TYRANNOSAURUS_REX, "hold"): 12,
    (TYRANNOSAURUS_REX, "recover"): 12,
    (COMPSOGNATHUS_LONGIPES, "recover"): 4,
    (COMPSOGNATHUS_LONGIPES_ROBOT, "recover"): 2,
}
RECAPTURED_INTERFACES = {
    (TYRANNOSAURUS_REX, "hold"): (17, "bipedal-heading-free/v1"),
    (TYRANNOSAURUS_REX, "recover"): (17, "bipedal-heading-free/v1"),
    (COMPSOGNATHUS_LONGIPES, "recover"): (7, "bipedal-heading-free/v1"),
    (COMPSOGNATHUS_LONGIPES_ROBOT, "recover"): (4, "bipedal-heading-free/v1"),
}


def test_recaptured_goldens_record_the_plant_they_were_taken_on():
    """A recapture is bound to its species' current physics: a later physics move fails HERE, by name.

    Without the binding the next dynamics edit would surface only as an
    unexplained trajectory mismatch; with it the failure says which capture
    to re-take (``reset_golden.py --recapture``) after the reset half has
    been shown to hold.
    """
    assert {key: record["physics_revision"] for key, record in RECAPTURES.items()} == RECAPTURED
    assert {
        key: (record["policy_interface_revision"], record["observation_schema"]) for key, record in RECAPTURES.items()
    } == RECAPTURED_INTERFACES
    versions = load_plant_versions()[1]
    for key, record in RECAPTURES.items():
        model_id = key[0]
        plant = current_plant_identity(model_id)
        assert (record["physics_revision"], record["physics_sha256"]) == (
            plant.physics_revision,
            plant.physics_sha256,
        ), f"{key} was recaptured on another {model_id} plant; re-take it with reset_golden.py --recapture"
        # The observation half is bound to its layout the same way: a later interface revision fails here.
        assert (record["policy_interface_revision"], record["observation_schema"]) == (
            plant.policy_interface_revision,
            versions[model_id].observation_schema,
        ), f"{key}'s observation was taken under another {model_id} interface; re-take it with --recapture"
        assert record["observation_includes_command_segment"] is True
        assert record["mujoco_version"] == GOLDEN["mujoco_version"] and record["reason"]


def test_the_reset_golden_helper_recaptures_a_capture_by_its_current_stage_id():
    """Decision D-D82 (R2) re-keyed the fixture and ``reset_golden.DEFAULT_SPEC`` together, so the spec names the
    ``hold`` and ``recover`` stages and ``reset_golden.py --recapture`` finds the T. rex hold capture by its current
    id: it re-takes that capture with its draw stream and observation unchanged, records the recapture, and leaves
    every other capture as stored.  A retired id names no capture."""
    assert {stage for _, stage, _, _ in reset_golden.DEFAULT_SPEC} == {"hold", "recover"}
    key = (TYRANNOSAURUS_REX, "hold")
    updated = reset_golden.recapture_fixture(GOLDEN, [key], reason="D-D82 (R2) helper check", source_commit="0" * 7)
    retaken = _flatten(updated["captures"])
    assert retaken.keys() == CAPTURES.keys()
    assert {other: retaken[other] for other in CAPTURES if other != key} == {
        other: record for other, record in CAPTURES.items() if other != key
    }
    assert retaken[key]["stage"] == "hold" and retaken[key]["seeds"].keys() == CAPTURES[key]["seeds"].keys()
    for seed, record in CAPTURES[key]["seeds"].items():
        for half in ("reset", "second_reset", "observation"):
            assert retaken[key]["seeds"][seed][half] == record[half], f"{key} seed {seed}: {half} moved"
    recorded = _flatten(updated["recaptures"])[key]
    assert (recorded["reason"], recorded["source_commit"]) == ("D-D82 (R2) helper check", "0000000")
    with pytest.raises(ValueError) as refused:
        reset_golden.recapture_fixture(GOLDEN, [(TYRANNOSAURUS_REX, "stance")], reason="unused")
    assert str(refused.value) == (
        "no capture named ['tyrannosaurus_rex/anatomical stance']; the spec names "
        "['compsognathus_longipes/anatomical recover', 'compsognathus_longipes/robot recover', "
        "'tyrannosaurus_rex/anatomical hold', 'tyrannosaurus_rex/anatomical recover']"
    )


@pytest.mark.parametrize("key", GOLDEN_KEYS, ids=GOLDEN_IDS)
def test_reset_draw_stream_matches_the_pre_bump_golden(key):
    """THE CONTRACT: qpos/qvel/push schedules/generator state after reset(seed), exact at 6 decimals.

    A reset draw added before the existing draws breaks this by design; the
    Phase C command hook draws nothing under ``command_mode = "none"``.
    """
    golden = CAPTURES[key]
    current = _replay(key)
    assert current["seeds"].keys() == golden["seeds"].keys()
    for seed, record in golden["seeds"].items():
        assert record["reset"]["rng_state"]["bit_generator"] == "PCG64"
        assert current["seeds"][seed]["reset"] == record["reset"], f"{key} seed {seed}: reset draw stream moved"
        # The unseeded follow-up reset: a draw consumed anywhere in reset()
        # -- even one whose value is discarded -- shifts every later episode.
        assert current["seeds"][seed]["second_reset"] == record["second_reset"], (
            f"{key} seed {seed}: the unseeded second reset moved (an extra RNG draw in reset?)"
        )
        assert record["second_reset"]["rng_state"] != record["reset"]["rng_state"]
        if key[1] == "recover":
            assert record["reset"]["push_schedule_starts"], f"{key} must exercise the push schedule"
            assert record["second_reset"]["push_schedule_starts"] != record["reset"]["push_schedule_starts"]


@pytest.mark.parametrize("key", GOLDEN_KEYS, ids=GOLDEN_IDS)
def test_reset_observation_is_byte_inert_except_the_trailing_zeros(key):
    golden = CAPTURES[key]
    current = _replay(key)
    for seed, record in golden["seeds"].items():
        before = np.asarray(record["observation"], dtype=np.float64)
        after = np.asarray(current["seeds"][seed]["observation"], dtype=np.float64)
        if key in RECAPTURES:
            # Re-taken after the bump, so the capture already ends in the
            # command segment: the whole observation must reproduce.
            np.testing.assert_array_equal(after, before, err_msg=f"{key} seed {seed}")
            np.testing.assert_array_equal(before[-COMMAND_WIDTH:], np.zeros(COMMAND_WIDTH))
            continue
        assert after.shape == (before.shape[0] + COMMAND_WIDTH,)
        np.testing.assert_array_equal(after[: before.shape[0]], before, err_msg=f"{key} seed {seed}")
        np.testing.assert_array_equal(after[before.shape[0] :], np.zeros(COMMAND_WIDTH))


@pytest.mark.parametrize("key", GOLDEN_KEYS, ids=GOLDEN_IDS)
def test_zero_action_trajectories_match_the_pre_bump_golden(key):
    """ADVISORY (amendment A4): stepping crosses the solver, so only the fixture's MuJoCo compares."""
    if mujoco.__version__ != GOLDEN["mujoco_version"]:
        pytest.skip(
            f"trajectory half is advisory: running mujoco {mujoco.__version__} != fixture {GOLDEN['mujoco_version']}"
        )
    golden = CAPTURES[key]
    current = _replay(key)
    for seed, record in golden["seeds"].items():
        np.testing.assert_allclose(
            np.asarray(current["seeds"][seed]["trajectory"], dtype=np.float64),
            np.asarray(record["trajectory"], dtype=np.float64),
            rtol=0.0,
            atol=1e-5,
            err_msg=f"{key} seed {seed}",
        )


# ---------------------------------------------------------------------------
# Observation layout on every species (decision D-C1)
# ---------------------------------------------------------------------------


def test_model_envs_lists_every_model():
    """The every-model tests below run on :data:`MODEL_ENVS`, so it names every model of the manifest, each once."""
    listed = [param.values[1] for param in MODEL_ENVS]
    assert len(listed) == len(set(listed)) and set(listed) == set(model_ids())


@pytest.mark.parametrize(("env_class", "model_id"), MODEL_ENVS)
def test_every_model_observation_ends_with_three_zero_command_dims(env_class, model_id):
    identity = current_plant_identity(model_id, verify_generated=False)
    env = env_class()
    try:
        obs, _ = env.reset(seed=3)
        assert obs.shape == (identity.observation_dim,)
        assert obs.dtype == np.float32
        np.testing.assert_array_equal(obs[-COMMAND_WIDTH:], np.zeros(COMMAND_WIDTH, dtype=np.float32))
        stepped, _, _, _, _ = env.step(np.zeros(env.action_space.shape, dtype=np.float32))
        np.testing.assert_array_equal(stepped[-COMMAND_WIDTH:], np.zeros(COMMAND_WIDTH, dtype=np.float32))

        space = env.observation_space
        assert space.shape == (identity.observation_dim,)
        assert space.dtype == np.float32
        assert np.all(np.isneginf(space.low)) and np.all(np.isposinf(space.high))
        assert env.command_mode == "none"
        assert env._command.dtype == np.float32 and env._command.shape == (COMMAND_WIDTH,)
    finally:
        env.close()


def test_observation_segments_end_with_the_command_segment_for_every_model():
    versions = load_plant_versions()[1]
    for env_class, model_id in ((param.values[0], param.values[1]) for param in MODEL_ENVS):
        env = env_class(reset_noise_scale=0.0)
        try:
            payload = _policy_interface_payload(env.model, env, versions[model_id])
        finally:
            env.close()
        segments = payload["observation_segments"]
        assert segments[-1] == {
            "name": COMMAND_SEGMENT_NAME,
            "width": COMMAND_WIDTH,
            "components": list(COMMAND_COMPONENTS),
            "frame": "body-relative",
            "range": [_canonical_float(-1.0), _canonical_float(1.0)],
        }, model_id
        assert [float(bound) for bound in segments[-1]["range"]] == [-1.0, 1.0]
        assert [segment["name"] for segment in segments].count(COMMAND_SEGMENT_NAME) == 1
        # The foot channels precede the command since plant_versions note 24 removed the target segments.
        assert segments[-2]["name"] == "foot_contact"
        assert payload["observation"]["shape"] == [
            current_plant_identity(model_id, verify_generated=False).observation_dim
        ]


# ---------------------------------------------------------------------------
# command_mode on the SB3 backend (decisions D-C5, D-C7)
# ---------------------------------------------------------------------------


def test_command_mode_none_is_inert_and_deterministic_on_sb3():
    explicit_a = TyrannosaurusRexAnatomicalEnv(reset_noise_scale=0.0, command_mode="none")
    explicit_b = TyrannosaurusRexAnatomicalEnv(reset_noise_scale=0.0, command_mode="none")
    plain = TyrannosaurusRexAnatomicalEnv(reset_noise_scale=0.0)
    try:
        for env in (explicit_a, explicit_b, plain):
            env.reset(seed=7)
        action = np.zeros(plain.action_space.shape, dtype=np.float32)
        for _ in range(30):
            for env in (explicit_a, explicit_b, plain):
                env.step(action)
        np.testing.assert_array_equal(explicit_a.data.qpos, explicit_b.data.qpos)
        np.testing.assert_array_equal(explicit_a.data.qpos, plain.data.qpos)
        for env in (explicit_a, explicit_b, plain):
            assert env.command_manifest() is None
            assert env.command_mode == "none"
            np.testing.assert_array_equal(env._command, np.zeros(COMMAND_WIDTH, dtype=np.float32))
            np.testing.assert_array_equal(env._draw_episode_command(), np.zeros(COMMAND_WIDTH, dtype=np.float32))
    finally:
        for env in (explicit_a, explicit_b, plain):
            env.close()


def test_command_hook_draws_no_rng_and_runs_after_every_reset_draw():
    """Decision D-C5, pinned on the hook itself rather than through its effects.

    Phase D replaced the hook body with a real draw under a live mode, so the
    ordering half is what keeps the seeded draw stream (the golden fixture) intact: the
    hook must see the NEW push schedule and the generator state the reset
    ends with, and its value must reach the reset observation.
    """
    from environments.shared.config import load_stage_config

    marker = np.asarray([0.125, -0.25, 0.5], dtype=np.float32)
    seen: dict[str, Any] = {}

    class RecordingEnv(TyrannosaurusRexAnatomicalEnv):
        def _draw_episode_command(self) -> np.ndarray:
            seen["rng_state"] = self.np_random.bit_generator.state
            seen["push_starts"] = np.array(self._push_schedule_starts, copy=True)
            seen["qpos"] = np.array(self.data.qpos, copy=True)
            seen["reference_heading"] = np.array(self._reference_heading_2d, copy=True)
            command: np.ndarray = marker.copy()
            return command

    env = RecordingEnv(**load_stage_config(TYRANNOSAURUS_REX, "recover")["env_kwargs"])
    try:
        env.reset(seed=5)
        previous_starts = np.array(env._push_schedule_starts, copy=True)
        seen.clear()
        obs, _ = env.reset(seed=11)
        # After every reset draw: nothing is drawn once the hook has run ...
        assert seen["rng_state"] == env.np_random.bit_generator.state
        # ... and the push schedule (the last draw) was already regenerated.
        np.testing.assert_array_equal(seen["push_starts"], env._push_schedule_starts)
        assert not np.array_equal(seen["push_starts"], previous_starts)
        np.testing.assert_array_equal(seen["qpos"], env.data.qpos)
        np.testing.assert_array_equal(seen["reference_heading"], env._reference_heading_2d)
        # Before _get_obs: the hook's value is what the reset observation carries.
        np.testing.assert_array_equal(obs[-COMMAND_WIDTH:], marker)
        np.testing.assert_array_equal(env._command, marker)
    finally:
        env.close()

    # Under "none" the hook never touches the generator: every attribute
    # access on np_random while it runs is an error.
    class _NoDraws:
        def __getattr__(self, name):
            raise AssertionError(f"_draw_episode_command touched np_random.{name} under command_mode 'none'")

    plain = TyrannosaurusRexAnatomicalEnv(reset_noise_scale=0.0)
    try:
        plain.reset(seed=3)
        real_generator = plain._np_random
        plain._np_random = _NoDraws()
        try:
            np.testing.assert_array_equal(plain._draw_episode_command(), np.zeros(COMMAND_WIDTH, dtype=np.float32))
        finally:
            plain._np_random = real_generator
    finally:
        plain.close()


@pytest.mark.parametrize(("env_class", "model_id"), MODEL_ENVS)
def test_heading_is_the_free_root_body_yaw(env_class, model_id):
    """The command frame's heading: a world yaw applied to the free root turns ``_heading()`` by that yaw."""
    env = env_class(reset_noise_scale=0.0)
    try:
        env.reset(seed=0)
        before = env._heading()
        yaw = 0.7
        turned = np.empty(4)
        mujoco.mju_mulQuat(turned, np.array([np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)]), env.data.qpos[3:7].copy())
        env.data.qpos[3:7] = turned
        # Leave the cached body transforms at the original heading.
        assert (env._heading() - before - yaw + np.pi) % (2 * np.pi) - np.pi == pytest.approx(0.0, abs=1e-9)
    finally:
        env.close()


@pytest.mark.parametrize(("env_class", "model_id"), MODEL_ENVS)
def test_the_controller_reads_the_root_heading_at_reset_and_every_step(env_class, model_id):
    """Turned well away from zero, the root's yaw is what the hook seeds the controller at (its current and first
    desired heading) and what every step's update reads, so a command is body-relative on every species."""
    config = DirectionCommandConfig(switch_interval_s=0.05, straight_probability=0.0, turn_increment_max=0.6)
    env = env_class(command_mode="heading_and_speed", command_config=config)
    try:
        env.reset(seed=3)
        yaw = 1.1
        turned = np.empty(4)
        mujoco.mju_mulQuat(turned, np.array([np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)]), env.data.qpos[3:7].copy())
        env.data.qpos[3:7] = turned
        mujoco.mj_forward(env.model, env.data)
        env._command = env._draw_episode_command()  # the hook, as reset() runs it after the pose
        heading = wrap_angle(env._heading())
        assert abs(heading) > 0.5
        assert env._command_state.current_heading == heading == env._command_state.desired_heading
        # Independent kinematics on a *copy* of each integrated pose. The
        # nine models exercise both 50 Hz and 100 Hz control intervals.
        scratch = mujoco.MjData(env.model)
        rng = np.random.default_rng(519)
        for _ in range(5):
            state = env._command_state
            _, _, _, _, info = env.step(rng.uniform(-0.18, 0.18, env.action_space.shape))
            scratch.qpos[:] = env.data.qpos
            mujoco.mj_kinematics(env.model, scratch)
            rotation = scratch.xmat[env._root_body_id].reshape(3, 3)
            measured = np.arctan2(rotation[1, 0], rotation[0, 0])
            rate = wrap_angle(measured - heading) / env.dt
            assert info["actual_heading"] == pytest.approx(measured, abs=1e-12)
            assert info["actual_yaw_rate"] == pytest.approx(rate, abs=1e-10)
            assert info["tracking_error_yaw"] == pytest.approx(abs(rate - float(state.physical[2])), abs=1e-10)
            assert env._command_state.current_heading == pytest.approx(measured, abs=1e-12)
            heading = measured
    finally:
        env.close()


@pytest.mark.parametrize("env_class", [BaseDinoEnv] + [param.values[0] for param in MODEL_ENVS])
def test_every_constructor_takes_command_mode_and_one_command_config(env_class):
    """Decision D-D2 on every signature: a constructor that kept a Phase C kwarg would put it into one species'
    effective [env] and move that species' task_sha256 alone."""
    parameters = inspect.signature(env_class).parameters
    assert parameters["command_mode"].default == "none" and parameters["command_config"].default is None
    assert not set(RETIRED_COMMAND_ENV_KEYS) & set(parameters)


@pytest.mark.parametrize("retired", RETIRED_COMMAND_ENV_KEYS)
@pytest.mark.parametrize(("env_class", "model_id"), MODEL_ENVS)
def test_every_model_constructor_refuses_each_retired_command_kwarg(env_class, model_id, retired):
    """D-D2 strictly (the maintainer's choice of 2026-10-05): a retired kwarg is a TypeError on every species, at
    its Phase C default too, so an env rebuilt from a record written before PR-9 fails loudly."""
    value = [0.0, 0.0] if retired.endswith("_range") else 0.0
    with pytest.raises(TypeError, match=retired):
        env_class(**{retired: value})


def test_live_modes_build_the_controller_and_refuse_settings_they_would_ignore():
    """Phase D (consolidation PR-9, D-D2): both live modes build the controller from ONE command_config; a config
    without a live mode, a live mode without a config (the dataclass defaults are T. rex-scale) and speed variation
    under "heading" (which holds cruise_speed) are refused at construction rather than ignored."""
    config = DirectionCommandConfig(cruise_speed=0.5)
    for env_class, mode in (
        (TyrannosaurusRexAnatomicalEnv, "heading"),
        (CompsognathusLongipesAnatomicalEnv, "heading_and_speed"),
    ):
        env = env_class(command_mode=mode, command_config=config)
        try:
            assert env.command_mode == mode and env.command_config is config
            assert env.direction_controller is not None and env.direction_controller.config is config
            assert env.command_manifest() == DirectionCommandController(config).manifest()
        finally:
            env.close()
    plain = TyrannosaurusRexAnatomicalEnv()
    try:
        assert plain.command_config is None and plain.direction_controller is None
        assert plain.command_manifest() is None
    finally:
        plain.close()
    with pytest.raises(ValueError, match="command_config needs a live command_mode"):
        TyrannosaurusRexAnatomicalEnv(command_config=config)
    for mode in ("heading", "heading_and_speed"):
        with pytest.raises(ValueError, match=f"command_mode='{mode}' needs a command_config"):
            TyrannosaurusRexAnatomicalEnv(command_mode=mode)
    for varied in (replace(config, speed_range=(0.25, 0.5)), replace(config, stop_probability=0.1)):
        with pytest.raises(ValueError, match="'heading' holds cruise_speed"):
            TyrannosaurusRexAnatomicalEnv(command_mode="heading", command_config=varied)
        TyrannosaurusRexAnatomicalEnv(command_mode="heading_and_speed", command_config=varied).close()
    with pytest.raises(TypeError, match="DirectionCommandConfig"):
        TyrannosaurusRexAnatomicalEnv(command_mode="heading_and_speed", command_config={"cruise_speed": 0.5})
    with pytest.raises(ValueError, match=re.escape(f"command_mode='bogus' is not one of {COMMAND_MODES}")):
        TyrannosaurusRexAnatomicalEnv(command_mode="bogus")
    for removed in RETIRED_COMMAND_ENV_KEYS:
        with pytest.raises(TypeError, match=removed):
            TyrannosaurusRexAnatomicalEnv(**{removed: 0.0})


def _command_stream_schedule_seed(seed: int, episode: int) -> int:
    """The schedule seed BaseDinoEnv's command stream gives episode *episode* after reset(seed=*seed*) (D-D60)."""
    stream = np.random.default_rng(np.random.SeedSequence([seed, episode, COMMAND_STREAM_DOMAIN]))
    return int(stream.integers(0, 2**32, dtype=np.uint64))


def test_a_live_mode_draws_nothing_from_the_reset_stream_of_a_pushed_stage():
    """Decision D-D60 on a pushed stage (it replaced D-C5's one draw on the reset stream): the schedule seed comes
    from the command stream, so the pushes, the pose and the generator state equal the "none" twin's."""
    kwargs = dict(load_stage_config(TYRANNOSAURUS_REX, "recover")["env_kwargs"])
    config = DirectionCommandConfig(switch_interval_s=0.05, straight_probability=0.0, turn_increment_max=0.6)
    live = TyrannosaurusRexAnatomicalEnv(command_mode="heading_and_speed", command_config=config, **kwargs)
    none = TyrannosaurusRexAnatomicalEnv(**kwargs)
    try:
        for seed in (11, 12):
            live.reset(seed=seed)
            none.reset(seed=seed)
            assert len(none._push_schedule_starts) > 0, "the recover stage schedules pushes"
            np.testing.assert_array_equal(live._push_schedule_starts, none._push_schedule_starts)
            np.testing.assert_array_equal(live._push_schedule_directions, none._push_schedule_directions)
            np.testing.assert_array_equal(live.data.qpos, none.data.qpos)
            assert live.direction_controller.schedule_seed == _command_stream_schedule_seed(seed, 0)
            assert live.np_random.bit_generator.state == none.np_random.bit_generator.state
    finally:
        live.close()
        none.close()


@pytest.mark.parametrize(("env_class", "model_id"), MODEL_ENVS)
def test_a_live_mode_seeds_at_reset_and_changes_only_the_command_segment(env_class, model_id):
    """The controller is seeded once per reset from the command stream (decision D-D60: nothing is drawn from the
    reset stream), the observation carries its normalised command, step() rewards before it advances and returns
    the next command; physics and termination match the same seeds under "none", and the reward and info differ
    exactly by the base env's tracking term, metrics and dwell.  The last holds with the reward rules that follow a
    live command held off (``_rewards_follow_command``, as the recipe env holds them): decision D-D62 reads the
    forward reference and the drift anchor from the command, and test_walk_command_mechanism.py tests those."""
    config = DirectionCommandConfig(switch_interval_s=0.05, straight_probability=0.0, turn_increment_max=0.6)
    live = env_class(command_mode="heading_and_speed", command_config=config)
    live._rewards_follow_command = lambda: False
    none = env_class()
    rng = np.random.default_rng(5)
    actions = rng.uniform(-0.05, 0.05, (12, *live.action_space.shape)).astype(np.float32)
    try:
        streams = []
        for seed in (11, 11, 12):
            obs, info = live.reset(seed=seed)
            plain_obs, plain_info = none.reset(seed=seed)
            schedule_seed = _command_stream_schedule_seed(seed, 0)
            assert live.direction_controller.schedule_seed == schedule_seed
            assert live.np_random.bit_generator.state == none.np_random.bit_generator.state
            assert info == plain_info
            np.testing.assert_array_equal(live.data.qpos, none.data.qpos)
            np.testing.assert_array_equal(obs[:-COMMAND_WIDTH], plain_obs[:-COMMAND_WIDTH])
            np.testing.assert_array_equal(obs[-COMMAND_WIDTH:], live._command_state.normalized)
            assert obs[-COMMAND_WIDTH] > 0.0 and np.all(np.abs(obs[-COMMAND_WIDTH:]) <= 1.0)
            assert live._command.flags.writeable and live._command is not live._command_state.normalized
            rows = [obs.copy()]
            for action in actions:
                executed = live._command_state
                stepped, reward, terminated, truncated, step_info = live.step(action)
                plain, plain_reward, plain_terminated, plain_truncated, plain_step_info = none.step(action)
                assert (terminated, truncated) == (plain_terminated, plain_truncated)
                tracking = step_info["reward_tracking"]
                assert 0.0 <= tracking <= live.tracking_weight
                assert reward == pytest.approx(plain_reward + tracking, rel=0, abs=1e-12)
                assert step_info["reward_total"] == pytest.approx(plain_step_info["reward_total"] + tracking, abs=1e-12)
                command_keys = {"reward_tracking", "tracking_dwell_s", *live._command_metrics}
                assert set(step_info) == set(plain_step_info) | command_keys
                excluded = command_keys | {"reward_total"}
                assert {k: v for k, v in step_info.items() if k not in excluded} == {
                    k: v for k, v in plain_step_info.items() if k not in excluded
                }
                np.testing.assert_array_equal(stepped[:-COMMAND_WIDTH], plain[:-COMMAND_WIDTH])
                assert live._command_state.time_s == pytest.approx(live._step_count * live.dt)
                assert live._command_state.event_id >= executed.event_id
                np.testing.assert_array_equal(stepped[-COMMAND_WIDTH:], live._command_state.normalized)
                assert live._command.flags.writeable and live._command is not live._command_state.normalized
                rows.append(stepped.copy())
                if terminated or truncated:
                    break
            assert live._command_state.event_id > 0, "the switch schedule fired"
            streams.append((schedule_seed, rows))
        assert streams[0][0] == streams[1][0] != streams[2][0]
        for first, second in zip(streams[0][1], streams[1][1], strict=True):
            np.testing.assert_array_equal(first, second)
    finally:
        live.close()
        none.close()


# ---------------------------------------------------------------------------
# Task fingerprint (amendments A1, A9)
# ---------------------------------------------------------------------------


def _fingerprint(**overrides):
    kwargs = dict(
        model_id=TYRANNOSAURUS_REX,
        stage=1,
        backend="stable-baselines3",
        env_kwargs=_TYRANNOSAURUS_REX_ENV,
        plant_identity=_FAKE_PLANT,
        perturbation_manifest=None,
    )
    kwargs.update(overrides)
    return compute_task_fingerprint(**kwargs)


def test_only_live_stages_carry_command_keys_and_a_command_section():
    """Both movement stages keep their live commands in the task fingerprint. Hold and recover stay command-free."""
    for model_id in model_ids():
        identity = current_plant_identity(model_id, verify_generated=False).to_dict()
        for stage_key, stage_config in load_all_stages(model_id).items():
            live = stage_config["name"] in {"locomote", "follow_direction"}
            payload = derive_stage_task_fingerprint(
                model_id=model_id,
                stage=stage_key,
                backend="stable-baselines3",
                env_kwargs=stage_config["env_kwargs"],
                plant_identity=identity,
                command_manifest=stage_command_manifest(model_id, stage_config["env_kwargs"]),
            )
            if live:
                assert COMMAND_ENV_KEYS_SET <= set(stage_config["env_kwargs"]), (model_id, stage_key)
                assert COMMAND_ENV_KEYS_SET <= set(payload["env"]) and "command" in payload, (model_id, stage_key)
                continue
            assert not COMMAND_ENV_KEYS_SET & set(stage_config["env_kwargs"]), (model_id, stage_key)
            assert not COMMAND_ENV_KEYS_SET & set(payload["env"]), (model_id, stage_key)
            assert "command" not in payload, (model_id, stage_key)


def test_command_kwargs_enter_the_task_fingerprint_and_a_live_mode_has_a_command_section():
    base = _fingerprint()
    assert not COMMAND_ENV_KEYS_SET & set(base["env"])
    assert "command" not in base
    # An explicit "none" is carved out too, whatever config it names: same hash.
    config = DirectionCommandConfig(cruise_speed=0.5, speed_range=(0.25, 0.75))
    explicit_none = _fingerprint(
        env_kwargs={**_TYRANNOSAURUS_REX_ENV, "command_mode": "none", "command_config": config}
    )
    assert explicit_none["task_sha256"] == base["task_sha256"]

    # (ii): a live mode keeps both keys, the config field by field (decision D-D2), moves the hash, and its
    # controller's manifest is the command section.
    live_env = {**_TYRANNOSAURUS_REX_ENV, "command_mode": "heading_and_speed", "command_config": config}
    manifest = DirectionCommandController(config).manifest()
    live = _fingerprint(env_kwargs=live_env, command_manifest=manifest)
    assert COMMAND_ENV_KEYS_SET <= set(live["env"])
    assert live["env"]["command_mode"] == "heading_and_speed"
    # Field by field as its task record: the fields added since (decision D-D60) only while set.
    assert live["env"]["command_config"] == {**config.task_record(), "speed_range": [0.25, 0.75]}
    assert set(asdict(config)) - set(config.task_record()) == set(DirectionCommandConfig.UNRECORDED_VALUES)
    assert live["command"] == json.loads(json.dumps(manifest))
    assert live["task_sha256"] != base["task_sha256"]
    retuned = replace(config, cruise_speed=0.6)
    other = _fingerprint(
        env_kwargs={**live_env, "command_config": retuned},
        command_manifest=DirectionCommandController(retuned).manifest(),
    )
    assert other["task_sha256"] != live["task_sha256"]
    # The manifest alone moves the hash: its schema and adapter version direction_commands.py.
    bumped = _fingerprint(env_kwargs=live_env, command_manifest={**manifest, "adapter": manifest["adapter"] + "+next"})
    assert bumped["env"] == live["env"] and bumped["task_sha256"] != live["task_sha256"]
    derived = derive_stage_task_fingerprint(
        model_id=TYRANNOSAURUS_REX,
        stage=1,
        backend="stable-baselines3",
        env_kwargs=live_env,
        plant_identity=_FAKE_PLANT,
        command_manifest=manifest,
    )
    assert derived == live

    # (iii): a manifest goes with a live mode and only with one: neither half is hashed without the other.
    for env_kwargs, command_manifest in ((_TYRANNOSAURUS_REX_ENV, manifest), (live_env, None)):
        with pytest.raises(TaskFingerprintError, match="exactly when command_mode is not 'none'"):
            _fingerprint(env_kwargs=env_kwargs, command_manifest=command_manifest)

    # (iv): no manifest while command_mode is "none"; under a live mode, the controller's, with the same config.
    env = TyrannosaurusRexAnatomicalEnv(reset_noise_scale=0.0)
    live_env = TyrannosaurusRexAnatomicalEnv(
        reset_noise_scale=0.0, command_mode="heading_and_speed", command_config=config
    )
    try:
        assert env.command_manifest() is None
        manifest = live_env.command_manifest()
        assert manifest == DirectionCommandController(config).manifest()
        assert json.loads(json.dumps(manifest["config"])) == live["env"]["command_config"]
        assert manifest["schema"] == "mesozoic.direction-commands/v2"
        assert "free_root_qpos" in manifest["heading_measurement"]
    finally:
        env.close()
        live_env.close()


@pytest.mark.parametrize("mode", ["none", "heading_and_speed"])
@pytest.mark.parametrize("retired", RETIRED_COMMAND_ENV_KEYS)
def test_the_task_fingerprint_refuses_each_retired_command_kwarg_by_name(retired, mode):
    """A record written before PR-9 carries the five at their inert values; the fingerprint refuses each by name,
    in every mode, rather than hash it into a task that matches nothing (the reader drops them first)."""
    value = [0.0, 0.0] if retired.endswith("_range") else 0.0
    env_kwargs: dict[str, Any] = {**_TYRANNOSAURUS_REX_ENV, "command_mode": mode, retired: value}
    manifest = None
    if mode != "none":
        config = DirectionCommandConfig(cruise_speed=0.5)
        env_kwargs["command_config"] = config
        manifest = DirectionCommandController(config).manifest()
    message = (
        rf"^\[env\] {retired}: retired by decision D-D2 \(consolidation PR-9\).*a record written before PR-9 "
        r"carries them, so drop command_frame\.RETIRED_COMMAND_ENV_KEYS from its env kwargs first$"
    )
    with pytest.raises(TaskFingerprintError, match=message):
        _fingerprint(env_kwargs=env_kwargs, command_manifest=manifest)
    with pytest.raises(TaskFingerprintError, match=message):
        stage_task_fingerprint(TYRANNOSAURUS_REX, "locomote", env_kwargs=env_kwargs, command_manifest=manifest)


#: What ``save_stage_config`` recorded for the five retired kwargs before PR-9: their inert defaults.
_PRE_PR9_RETIRED_RECORD = {
    "command_speed_range": [0.0, 0.0],
    "command_lateral_range": [0.0, 0.0],
    "command_yaw_rate_max": 0.0,
    "command_switch_interval": 0.0,
    "command_switch_jitter": 0.0,
}
#: The compsognathus push knobs the quiet-task encoding drops only when none is configured (task_fingerprint.py).
_COMPSOGNATHUS_LONGIPES_PUSH_KEYS = (
    "perturbation_capture_velocity_multiple",
    "perturbation_interval",
    "perturbation_jitter",
    "perturbation_duration",
    "perturbation_direction",
)
#: A record written before PR-9 ran command_mode "none". Only hold and recover still do.
_STAGES = [
    pytest.param(model_id, entry.id, id=f"{model_id.species}-{model_id.embodiment}-{entry.id}")
    for model_id in model_ids()
    for entry in load_stage_manifest(model_id).stages
    if entry.id in {"hold", "recover"}
]


@pytest.mark.parametrize(("model_id", "stage"), _STAGES)
def test_a_record_written_before_pr9_rebuilds_its_stage_once_the_retired_keys_are_dropped(tmp_path, model_id, stage):
    """Runs recorded before PR-9 are not kept rebuildable from their recorded constructor kwargs (the maintainer's
    choice of 2026-10-05): the constructors refuse the five, and the fingerprint, by this PR's default, refuses them
    by name.  A reader that drops RETIRED_COMMAND_ENV_KEYS builds the env and re-derives the task the record names,
    as before PR-9."""
    env_class = get_species_config(model_id).env_class
    path = save_stage_config(
        tmp_path, stage, load_stage_config(model_id, stage), "PPO", env_class=env_class, model_id=model_id
    )
    record = json.loads(path.read_text())["reward_weights"]
    assert record.pop("command_config") is None and record["command_mode"] == "none"
    recorded = {**record, **_PRE_PR9_RETIRED_RECORD}  # this stage's record as save_stage_config wrote it before PR-9
    with pytest.raises(TypeError, match="command_"):
        env_class(**recorded)
    with pytest.raises(TaskFingerprintError, match="RETIRED_COMMAND_ENV_KEYS"):
        stage_task_fingerprint(model_id, stage, env_kwargs=recorded)
    kept = {key: value for key, value in recorded.items() if key not in RETIRED_COMMAND_ENV_KEYS}
    env_class(**kept).close()
    committed = stage_task_fingerprint(model_id, stage)["task_sha256"]
    derived = stage_task_fingerprint(model_id, stage, env_kwargs=kept)["task_sha256"]
    if model_id.species == "compsognathus_longipes" and kept["perturbation_capture_velocity_multiple"] == 0.0:
        # Unchanged by PR-9: the record writes out compsognathus's disabled push knobs, which the quiet-task
        # encoding keeps only when none is configured, so it names this task with those knobs explicit.
        explicit = {key: kept[key] for key in _COMPSOGNATHUS_LONGIPES_PUSH_KEYS}
        toml_env = load_stage_config(model_id, stage)["env_kwargs"]
        assert derived == stage_task_fingerprint(model_id, stage, env_kwargs={**toml_env, **explicit})["task_sha256"]
        kept = {key: value for key, value in kept.items() if key not in _COMPSOGNATHUS_LONGIPES_PUSH_KEYS}
        derived = stage_task_fingerprint(model_id, stage, env_kwargs=kept)["task_sha256"]
    assert derived == committed


# ---------------------------------------------------------------------------
# Recovery-calibration restamp (decision D-C2, amendment A13)
# ---------------------------------------------------------------------------

CALIBRATED_MODELS = (COMPSOGNATHUS_LONGIPES, COMPSOGNATHUS_LONGIPES_ROBOT)
#: Both profiles were re-measured for plant_versions note 24 (decision D-D59: the prey and height-jitter reset draws
#: removed, so every push schedule moved), and neither recorded a restamp until decision D-D82 (R2, below): the
#: robot's Phase C restamp and D-D33 identity migration described its earlier profile, so the restamp and migration
#: tests below roll a committed profile back synthetically.  Per model: the physics and policy interface revisions it
#: was measured on, its calibration_id suffix and its measurement artifact under environments/<species>/data/.
MEASURED_PROFILES = {
    COMPSOGNATHUS_LONGIPES: (4, 7, "fixed-command-recovery-2026-11-v4", "recovery_calibration_anatomical_r4.json.gz"),
    COMPSOGNATHUS_LONGIPES_ROBOT: (2, 4, "fixed-command-recovery-2026-11-v2", "recovery_calibration_robot_r2.json.gz"),
}
#: The identity migration's recorded reason and the one schema it migrated from (decision D-D33).
IDENTITY_MIGRATION_REASON = "plant_versions note 19 (D-D33)"
PRE_D_D33_PROFILE_SCHEMA = "mesozoic.recovery-calibration/v1"
CONFIGS_ROOT = Path(__file__).resolve().parents[3] / "configs"
#: The species IDs a schema-v1 profile named the two models by, read from the one measurement recorded under them
#: (data/recovery_calibration_v1.json measured both models, anatomical first), so no retired ID is written here.
PRE_D_D33_SPECIES = dict(
    zip(
        CALIBRATED_MODELS,
        json.loads(
            (CONFIGS_ROOT.parent / "environments/compsognathus_longipes/data/recovery_calibration_v1.json").read_text(
                encoding="utf-8"
            )
        )["provenance"]["arguments"]["species"],
        strict=True,
    )
)
#: The replaced identity a synthetic roll-back records: one interface revision behind, with a stand-in interface
#: digest and task hash, and the commit a test passes explicitly so the result does not depend on the checkout.
_PREVIOUS_INTERFACE_SHA256 = "sha256:" + "a" * 64
_PREVIOUS_TASK_SHA256 = "sha256:" + "b" * 64
_RESTAMP_COMMIT = "0" * 40
#: The one restamp each committed profile records (decision D-D82, R2), restamped, not re-measured (D-C2's
#: precedent): the recover stage id (was recovery) enters the recover task fingerprint, so only the task digest
#: moved.  The reason it recorded, the commit the R2 branch started from, and per model the task digest it replaced.
D_D82_RESTAMP_REASON = (
    "D-D82 (R2): the recover stage id (was recovery) enters the recover task fingerprint, so its task digest moves "
    "with the task otherwise unchanged; capability_spec.gate_kind recovery_quality/v1 -> recover_quality/v1 is the "
    "same gate under its new name, thresholds unchanged; restamped, not re-measured (D-C2's precedent)"
)
D_D82_RESTAMP_COMMIT = "d847cc7db17234e500332bc185d0a16b8f9de603"
PRE_D_D82_TASK_SHA256 = {
    COMPSOGNATHUS_LONGIPES: "sha256:67cdf03c33e2d0573fae38182fe97eb8571ff89277e7fb0f5b78a8476246a7bc",
    COMPSOGNATHUS_LONGIPES_ROBOT: "sha256:f65caef892e66b0fd240c12948238136be723105654b070f07524c093beb125d",
}


def _committed_profile(model_id: ModelId) -> tuple[Path, str, dict[str, Any]]:
    path = model_id.path(CONFIGS_ROOT) / "recovery_calibration.json"
    text = path.read_text(encoding="utf-8")
    return path, text, json.loads(text)


def _render(profile: dict[str, Any]) -> str:
    return json.dumps(profile, indent=2, ensure_ascii=False) + "\n"


def _one_revision_behind(profile: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """*profile* one interface revision behind (what a restamp finds after an interface-only revision), and the
    replaced identity's fields, in the order a restamp entry records them."""
    profile = copy.deepcopy(profile)
    identity = dict(profile["plant_identity"])
    identity["policy_interface_revision"] -= 1
    identity["policy_interface_sha256"] = _PREVIOUS_INTERFACE_SHA256
    profile["plant_identity"] = identity
    profile["task_sha256"] = _PREVIOUS_TASK_SHA256
    replaced = {
        "previous_policy_interface_revision": identity["policy_interface_revision"],
        "previous_policy_interface_sha256": _PREVIOUS_INTERFACE_SHA256,
        "previous_task_sha256": _PREVIOUS_TASK_SHA256,
    }
    return profile, replaced


def _write(model_id: ModelId, root: Path, profile: dict[str, Any]) -> Path:
    path = model_id.path(root) / "recovery_calibration.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(_render(profile), encoding="utf-8")
    return path


def _pre_restamp_copy(model_id: ModelId, root: Path, reason: str) -> tuple[Path, dict[str, Any]]:
    """The committed profile one interface revision behind, at the current schema, and the profile a restamp
    recording *reason* at :data:`_RESTAMP_COMMIT` must turn it into (the committed one, its D-D82 entry kept, plus
    that entry)."""
    committed = _committed_profile(model_id)[2]
    behind, replaced = _one_revision_behind(committed)
    expected = {
        **committed,
        "restamp_history": [
            *committed["restamp_history"],
            {"restamped_at_commit": _RESTAMP_COMMIT, **replaced, "reason": reason},
        ],
    }
    return _write(model_id, root, behind), expected


def _pre_migration_copy(model_id: ModelId, root: Path) -> tuple[Path, dict[str, Any]]:
    """The committed profile as a schema-v1 profile one interface revision behind (what ``--migrate-identity``
    found, decision D-D33), and the profile the migration must turn it into at :data:`_RESTAMP_COMMIT` (the
    committed one, its D-D82 entry kept, plus the migration's entry).

    The schema, the species ID of its date, the ``calibration_id`` it named and the measurement under that
    species' directory are the v1 profile's; of the replaced plant identity, the tool reads only the physics digest
    and the interface fields its entry records.
    """
    committed = _committed_profile(model_id)[2]
    behind, replaced = _one_revision_behind(committed)
    species = PRE_D_D33_SPECIES[model_id]
    suffix = committed["calibration_id"].removeprefix(f"{model_id.species}-{model_id.embodiment}-")
    profile: dict[str, Any] = {}
    for key, value in behind.items():
        if key == "schema":
            profile[key] = PRE_D_D33_PROFILE_SCHEMA
        elif key == "species":
            profile[key] = species
        elif key == "embodiment":
            continue
        elif key == "calibration_id":
            profile[key] = f"{species}-{suffix}"
        elif key == "provenance":
            artifact = Path("environments", species, "data", Path(value["measurement_artifact"]).name)
            profile[key] = {**value, "measurement_artifact": artifact.as_posix()}
        else:
            profile[key] = value
    entry = {
        "restamped_at_commit": _RESTAMP_COMMIT,
        "previous_identity": {
            "schema": PRE_D_D33_PROFILE_SCHEMA,
            "species": species,
            "calibration_id": profile["calibration_id"],
        },
        **replaced,
        "reason": IDENTITY_MIGRATION_REASON,
    }
    return _write(model_id, root, profile), {**committed, "restamp_history": [*committed["restamp_history"], entry]}


def _committed_copy(model_id: ModelId, root: Path) -> Path:
    path = model_id.path(root) / "recovery_calibration.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(model_id.path(CONFIGS_ROOT) / "recovery_calibration.json", path)
    return path


@pytest.mark.parametrize("model_id", CALIBRATED_MODELS, ids=lambda m: f"{m.species}-{m.embodiment}")
def test_committed_recovery_profiles_load_and_agree_with_their_measurements(model_id, tmp_path):
    """Each committed profile was measured on its model's current plant (plant_versions note 24), records one
    restamp, decision D-D82's (R2: the recover stage id moved its task digest; nothing was re-measured), restamps
    nothing more, and is read off the measurement it names: the quiet safe set and height reference, the selection
    rule's multiple and the push the selected zero-command held-out panel was rolled under."""
    from environments.shared.recovery_calibration import load_recovery_calibration
    from environments.shared.scripts import restamp_recovery_calibration as tool

    physics, interface, suffix, artifact_name = MEASURED_PROFILES[model_id]
    _, text, profile = _committed_profile(model_id)
    assert load_recovery_calibration(model_id).profile == profile
    identity = current_plant_identity(model_id)
    assert profile["plant_identity"] == identity.to_dict()
    assert (identity.physics_revision, identity.policy_interface_revision) == (physics, interface)
    assert profile["calibration_id"] == f"{model_id.species}-{model_id.embodiment}-{suffix}"
    assert profile["capability_spec"]["gate_kind"] == "recover_quality/v1"
    assert profile["restamp_history"] == [
        {
            "restamped_at_commit": D_D82_RESTAMP_COMMIT,
            "previous_policy_interface_revision": interface,
            "previous_policy_interface_sha256": identity.policy_interface_sha256,
            "previous_task_sha256": PRE_D_D82_TASK_SHA256[model_id],
            "reason": D_D82_RESTAMP_REASON,
        }
    ]
    assert profile["task_sha256"] != PRE_D_D82_TASK_SHA256[model_id]
    provenance = profile["provenance"]
    assert provenance["measurement_artifact"] == f"environments/{model_id.species}/data/{artifact_name}"
    raw = gzip.decompress((CONFIGS_ROOT.parent / provenance["measurement_artifact"]).read_bytes())
    assert "sha256:" + hashlib.sha256(raw).hexdigest() == provenance["measurement_uncompressed_sha256"]
    evidence = json.loads(raw)
    assert evidence["schema_version"] == 2 and ModelId.from_record(evidence) == model_id
    asset_path = profile["plant_identity"]["model_path"]
    assert (
        evidence["provenance"]["source_sha256"][asset_path]
        == hashlib.sha256((CONFIGS_ROOT.parent / asset_path).read_bytes()).hexdigest()
    )
    quiet = evidence["quiet_calibration"]
    assert profile["safe_set"] == quiet["safe_set"]
    assert profile["height_reference_m"] == quiet["height_reference_m"]
    qualified = [
        panel["perturbation"]["capture_velocity_multiple"]
        for panel in evidence["selection_panels"]
        if panel["summary"]["episode_success_fraction"] <= 0.5 and panel["summary"]["full_horizon_fraction"] >= 0.25
    ]
    selected = evidence["selected_capture_velocity_multiple"]
    assert selected == min(qualified)
    (heldout,) = [
        panel
        for panel in evidence["heldout_diagnostic_panels"]
        if panel["controller_id"] == "zero_command_pd"
        and panel["perturbation"]["capture_velocity_multiple"] == selected
    ]
    assert profile["derived_push_manifest"] == heldout["perturbation"]
    assert profile["control_dt_s"] == heldout["discrete_timing"]["control_dt_s"]
    measured_env = json.loads(json.dumps(load_stage_config(model_id, "recover")["env_kwargs"]))
    assert profile["recovery_env_kwargs"] == measured_env
    assert measured_env["perturbation_capture_velocity_multiple"] == selected
    path = _committed_copy(model_id, tmp_path / "configs")
    assert tool.restamp_recovery_calibration(model_id, path=path) is False
    assert path.read_text(encoding="utf-8") == text


def test_restamp_recovery_calibration_is_idempotent_and_refuses_a_physics_change(tmp_path):
    from environments.shared.scripts import restamp_recovery_calibration as tool

    root = tmp_path / "configs"
    # A committed profile one interface revision behind: a plain restamp must give back the committed bytes plus
    # one entry naming the replaced identity (no previous_identity: only the D-D33 migration renamed a model),
    # appended after the D-D82 entry the committed profile records.
    # The recorded commit is passed explicitly so the replay does not depend on the checkout's HEAD.
    for model_id in CALIBRATED_MODELS:
        path, expected = _pre_restamp_copy(model_id, root, "r99 interface bump")
        assert (
            tool.restamp_recovery_calibration(model_id, path=path, commit=_RESTAMP_COMMIT, reason="r99 interface bump")
            is True
        )
        assert path.read_text(encoding="utf-8") == _render(expected), model_id

    # Second run through the CLI, over both default models: a byte no-op, no history append.
    before = {
        model_id: (model_id.path(root) / "recovery_calibration.json").read_bytes() for model_id in CALIBRATED_MODELS
    }
    assert tool.main(["--configs-root", str(root)]) == 0
    for model_id in CALIBRATED_MODELS:
        after = (model_id.path(root) / "recovery_calibration.json").read_bytes()
        assert after == before[model_id], model_id
        assert len(json.loads(after)["restamp_history"]) == 2  # the committed D-D82 entry and the r99 one

    # A physics change needs a real recalibration, not a restamp.
    path = COMPSOGNATHUS_LONGIPES.path(root) / "recovery_calibration.json"
    profile = json.loads(path.read_text(encoding="utf-8"))
    profile["plant_identity"]["physics_sha256"] = "sha256:" + "0" * 64
    profile["task_sha256"] = "sha256:" + "1" * 64
    foreign = json.dumps(profile, indent=2, ensure_ascii=False) + "\n"
    path.write_text(foreign, encoding="utf-8")
    with pytest.raises(tool.RestampError, match="physics change"):
        tool.restamp_recovery_calibration(COMPSOGNATHUS_LONGIPES, path=path)
    assert tool.main(["--model-id", "compsognathus_longipes", "anatomical", "--configs-root", str(root)]) == 1
    assert path.read_text(encoding="utf-8") == foreign  # never writes on a refusal

    # A changed task (recovery_env_kwargs) is refused the same way.
    shutil.copy(COMPSOGNATHUS_LONGIPES.path(CONFIGS_ROOT) / "recovery_calibration.json", path)
    profile = json.loads(path.read_text(encoding="utf-8"))
    profile["recovery_env_kwargs"]["perturbation_interval"] = 99.0
    path.write_text(json.dumps(profile, indent=2) + "\n", encoding="utf-8")
    with pytest.raises(tool.RestampError, match="recovery_env_kwargs differ"):
        tool.restamp_recovery_calibration(COMPSOGNATHUS_LONGIPES, path=path)

    # An unknown model is a refusal (the function's RestampError; the CLI's usage error, exit 2), not a traceback.
    # (The function checks the profile names the model before it reads the model's stage config.)
    with pytest.raises(tool.RestampError, match="is not a recovery calibration of stegosaurus_stenops/anatomical"):
        tool.restamp_recovery_calibration(ModelId("stegosaurus_stenops", "anatomical"), path=path)
    with pytest.raises(SystemExit) as usage:
        tool.main(["--model-id", "stegosaurus_stenops", "anatomical", "--configs-root", str(root)])
    assert usage.value.code == 2


def test_restamp_refuses_the_other_embodiments_profile_and_one_that_names_half_its_model(tmp_path):
    """Decision D-D33 (review H3): the restamp target is the model, both fields; never matched on species."""
    from environments.shared.scripts import restamp_recovery_calibration as tool

    robot_profile = _committed_profile(COMPSOGNATHUS_LONGIPES_ROBOT)[2]
    path = _write(COMPSOGNATHUS_LONGIPES, tmp_path, robot_profile)
    with pytest.raises(tool.RestampError, match="is not a recovery calibration of compsognathus_longipes/anatomical"):
        tool.restamp_recovery_calibration(COMPSOGNATHUS_LONGIPES, path=path)
    halved = {key: value for key, value in _committed_profile(COMPSOGNATHUS_LONGIPES)[2].items() if key != "embodiment"}
    path.write_text(_render(halved), encoding="utf-8")
    with pytest.raises(tool.RestampError, match="does not name its model.*embodiment"):
        tool.restamp_recovery_calibration(COMPSOGNATHUS_LONGIPES, path=path)
    # A schema-v1 profile is the migration's, never a plain restamp's.
    path, _ = _pre_migration_copy(COMPSOGNATHUS_LONGIPES_ROBOT, tmp_path / "v1")
    with pytest.raises(tool.RestampError, match="--migrate-identity migrates it"):
        tool.restamp_recovery_calibration(COMPSOGNATHUS_LONGIPES_ROBOT, path=path)


@pytest.mark.parametrize("model_id", CALIBRATED_MODELS, ids=lambda m: f"{m.species}-{m.embodiment}")
def test_migrate_identity_rebuilds_the_committed_profile_from_a_schema_v1_form(model_id, tmp_path):
    """``--migrate-identity`` (decision D-D33, plan section 3.5) turns the schema-v1 form of a committed profile
    into that profile plus the migration's entry, byte for byte, and a second run is a byte no-op."""
    from environments.shared.scripts import restamp_recovery_calibration as tool

    path, expected = _pre_migration_copy(model_id, tmp_path / "configs")
    assert json.loads(path.read_text(encoding="utf-8"))["schema"] == PRE_D_D33_PROFILE_SCHEMA
    assert (
        tool.migrate_recovery_calibration_identity(
            model_id, path=path, commit=_RESTAMP_COMMIT, reason=IDENTITY_MIGRATION_REASON
        )
        is True
    )
    migrated = path.read_text(encoding="utf-8")
    assert migrated == _render(expected)
    assert tool.migrate_recovery_calibration_identity(model_id, path=path, reason=IDENTITY_MIGRATION_REASON) is False
    assert path.read_text(encoding="utf-8") == migrated


def test_migrate_identity_refuses_another_models_profile_and_a_changed_plant_or_task(tmp_path):
    from environments.shared.scripts import restamp_recovery_calibration as tool

    def refused(model_id: ModelId, path: Path, match: str) -> None:
        before = path.read_bytes()
        with pytest.raises(tool.RestampError, match=match):
            tool.migrate_recovery_calibration_identity(model_id, path=path, reason=IDENTITY_MIGRATION_REASON)
        assert path.read_bytes() == before  # never writes on a refusal

    # The robot's schema-v1 profile offered for the anatomical model: the identity is the directory's, checked by
    # the measured task and the physics digest, so the other embodiment's profile is refused (review H3).
    path, _ = _pre_migration_copy(COMPSOGNATHUS_LONGIPES_ROBOT, tmp_path / "robot")
    refused(COMPSOGNATHUS_LONGIPES, path, "recovery_env_kwargs differ|not this model's")
    path, _ = _pre_migration_copy(COMPSOGNATHUS_LONGIPES_ROBOT, tmp_path / "physics")
    profile = json.loads(path.read_text(encoding="utf-8"))
    profile["plant_identity"]["physics_sha256"] = "sha256:" + "0" * 64
    path.write_text(_render(profile), encoding="utf-8")
    refused(COMPSOGNATHUS_LONGIPES_ROBOT, path, "not this model's")
    path, _ = _pre_migration_copy(COMPSOGNATHUS_LONGIPES_ROBOT, tmp_path / "task")
    profile = json.loads(path.read_text(encoding="utf-8"))
    profile["recovery_env_kwargs"]["perturbation_interval"] = 99.0
    path.write_text(_render(profile), encoding="utf-8")
    refused(COMPSOGNATHUS_LONGIPES_ROBOT, path, "recovery_env_kwargs differ")
    # A schema-v1 profile that already names an embodiment is not guessed at.
    path, _ = _pre_migration_copy(COMPSOGNATHUS_LONGIPES_ROBOT, tmp_path / "half")
    profile = json.loads(path.read_text(encoding="utf-8"))
    path.write_text(_render({**profile, "embodiment": "robot"}), encoding="utf-8")
    refused(COMPSOGNATHUS_LONGIPES_ROBOT, path, "already records an embodiment")
    # A current-schema profile is migrated only when it is already the model's current one (a byte no-op).
    path, _ = _pre_restamp_copy(COMPSOGNATHUS_LONGIPES_ROBOT, tmp_path / "behind", IDENTITY_MIGRATION_REASON)
    refused(COMPSOGNATHUS_LONGIPES_ROBOT, path, "only a schema-v1 profile")
    # The CLI mode records its own reason, never the Phase C default.
    with pytest.raises(SystemExit) as usage:
        tool.main(["--migrate-identity", "--configs-root", str(tmp_path / "robot")])
    assert usage.value.code == 2


def test_restamp_recovery_calibration_records_the_given_reason(tmp_path):
    """A later interface-only revision must name its own reason; the Phase C text is only the default."""
    from environments.shared.scripts import restamp_recovery_calibration as tool
    from environments.shared.scripts.restamp_recovery_calibration import RESTAMP_REASON

    root = tmp_path / "named"
    path, _ = _pre_restamp_copy(COMPSOGNATHUS_LONGIPES_ROBOT, root, "r99 bump")
    assert (
        tool.main(
            ["--model-id", "compsognathus_longipes", "robot", "--configs-root", str(root), "--reason", "r99 bump"]
        )
        == 0
    )
    history = json.loads(path.read_text(encoding="utf-8"))["restamp_history"]
    assert [item["reason"] for item in history] == [D_D82_RESTAMP_REASON, "r99 bump"]
    assert history[-1]["previous_task_sha256"] == _PREVIOUS_TASK_SHA256

    path, _ = _pre_restamp_copy(COMPSOGNATHUS_LONGIPES_ROBOT, tmp_path / "default", RESTAMP_REASON)
    assert (
        tool.main(["--model-id", "compsognathus_longipes", "robot", "--configs-root", str(tmp_path / "default")]) == 0
    )
    assert [item["reason"] for item in json.loads(path.read_text(encoding="utf-8"))["restamp_history"]] == [
        D_D82_RESTAMP_REASON,
        RESTAMP_REASON,
    ]

    path, _ = _pre_restamp_copy(COMPSOGNATHUS_LONGIPES_ROBOT, tmp_path / "blank", "unused")
    with pytest.raises(tool.RestampError, match="non-empty"):
        tool.restamp_recovery_calibration(COMPSOGNATHUS_LONGIPES_ROBOT, path=path, reason="  ")
