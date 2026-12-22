"""The T. rex's opt-in per-foot CoP band (docs/investigations/TREX_STANCE_SYMMETRY_AND_FOOT_2026_10.md §20.2, decision D-D40).

The stance4 decision table's line 5 names it: if the stagger penalty does not hold fore-aft from scratch, the next round tests a
per-foot centre-of-pressure band.  Off by default, and off it changes nothing: no reward, no info key, no trajectory,
no task fingerprint, no recorded stage config, and the env never loads the band's reader.  On, per foot k:

    u_k = max(excess(whole-foot CoP, [lower, upper]), excess(pad CoP, [pad_lower, pad_upper]))
    g_k = the load guard: 0 when the foot is unloaded or stands off its pad, or carries at most
          full_price_load_share of the two limbs' floor load; 1 from min_load_share up; linear between
          (info <s>_cop_band_guard; <s>_cop_band_counted is 1 only at g_k = 1)
    q_k = g_k * exp(-(u_k / tolerance)^2)
    reward = -w * mean_k (1 - q_k)

These tests exercise the settle gate, which pays after stance_width_settle_steps. Arm M Hold applies the
load guard from step 1 (test_anatomical_stance_terms_gate.py).

The whole-foot CoP is the judge's K2b reading for the step (every floor contact of the limb over the step's
substeps, span half-lengths), computed with the recorder's reduction fused into one pass per step, in the neutral
environments/shared/floor_contact package so the env imports nothing from gait, and loads none of it at run time
(floor_contact/step_cop.py); the tests pin it to the recorder bit for bit, to the shared reduction functions bit for
bit on synthetic contacts, to an independent mj_contactForce computation on hand-posed states, and to a golden band-on
rollout, so a later change to the shared reduction or the fused reader cannot move the reward unseen.  The env
computes the guard, quality and term on Python floats; the tests pin every value to the pure reward functions byte
for byte.

Every test starts from the hold stage's env kwargs with the stagger keys removed, so "off" means off.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import math
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import mujoco
import numpy as np
import pytest

from environments.shared import symmetry as SY
from environments.shared.config import load_stage_config, save_stage_config
from environments.shared.direction_commands import stand_weights_of
from environments.shared.floor_contact import reduction
from environments.shared.floor_contact.morphology import Morphology
from environments.shared.floor_contact.step_cop import StepCopReading
from environments.shared.gait.recorder import SubstepContactRecorder
from environments.shared.gait.stance_metrics import whole_foot_cop
from environments.shared.model_id import ModelId
from environments.shared.reward_functions import (
    band_excess,
    cop_band_load_guard,
    reward_biped_cop_band,
    reward_stance_cop_band,
)
from environments.shared.stage_manifest import load_stage_manifest
from environments.shared.task_fingerprint import stage_task_fingerprint
from environments.tyrannosaurus_rex.anatomical.env import TyrannosaurusRexAnatomicalEnv

TYRANNOSAURUS_REX = ModelId("tyrannosaurus_rex", "anatomical")
OPTION_KEYS = (
    "stance_cop_band_weight",
    "stance_cop_band_lower",
    "stance_cop_band_upper",
    "stance_cop_band_pad_lower",
    "stance_cop_band_pad_upper",
    "stance_cop_band_tolerance",
    "stance_cop_band_full_price_load_share",
    "stance_cop_band_min_load_share",
)
DEFAULTS = {
    "stance_cop_band_weight": 0.0,
    "stance_cop_band_lower": -0.6,
    "stance_cop_band_upper": 0.4,
    "stance_cop_band_pad_lower": -0.65,
    "stance_cop_band_pad_upper": 0.65,
    "stance_cop_band_tolerance": 0.357,
    "stance_cop_band_full_price_load_share": 0.25,
    "stance_cop_band_min_load_share": 0.35,
}
PER_FOOT = ("foot_cop", "pad_cop", "load_share", "digit_share", "guard", "counted", "quality")
BAND_INFO_KEYS = {f"{side}_cop_band_{name}" for side in "rl" for name in PER_FOOT} | {
    "stance_cop_band_quality",
    "reward_stance_cop_band",
}
#: The screened dose (D-D40): the stagger term's maximum price.
ON = {"stance_cop_band_weight": 0.30}
SETTLE_STEPS = 250
#: The right hip swung back from the settled stance until the right foot's whole-foot CoP sits just past the band's toe
#: edge (+0.66 against the upper edge 0.4; the pad CoP +0.33, inside its band), both feet fully counted (load shares
#: 0.48 / 0.52): 0.025 rad on physics r13 (D-D85).  Through physics r12 this state was both ankles opened (0.06 rad on
#: r9, 0.135 rad on r10 to r12); on r13's shorter foot the opened ankles' servos carry the CoP to the heel instead.
SWUNG_HIP = {"r_hip_pitch": 0.025}


def _off_kwargs() -> dict:
    """Isolate the band under the settle gate used by the golden rollout and Recovery."""
    kwargs = dict(load_stage_config(TYRANNOSAURUS_REX, "hold")["env_kwargs"])
    kwargs["stance_terms_gate"] = "settle"
    for key in ("stance_stagger_weight", "stance_stagger_tolerance_m", *OPTION_KEYS):
        kwargs.pop(key, None)
    return kwargs


@pytest.fixture(scope="module")
def off_kwargs():
    return _off_kwargs()


def _pair(kwargs_a, kwargs_b, steps, seed=3052, amplitude=0.05):
    """Two envs, same seed, same actions: per step (reward, info, qpos) for each."""
    envs = [TyrannosaurusRexAnatomicalEnv(**kwargs_a), TyrannosaurusRexAnatomicalEnv(**kwargs_b)]
    try:
        for env in envs:
            env.reset(seed=seed)
        rng = np.random.default_rng(seed)
        rows = []
        for _ in range(steps):
            action = rng.uniform(-amplitude, amplitude, 15)
            out = []
            for env in envs:
                _, reward, terminated, truncated, info = env.step(action)
                out.append((reward, info, env.data.qpos.copy(), terminated or truncated))
            rows.append(out)
            if out[0][3] or out[1][3]:
                break
        return rows
    finally:
        for env in envs:
            env.close()


def _bytes(value) -> bytes:
    return np.float64(value).tobytes()


def _guard(share, loaded, kwargs=None):
    """The load guard by the formula: 0 off (unloaded or off the pad), a linear ramp in the share between."""
    k = {**DEFAULTS, **(kwargs or {})}
    low, high = k["stance_cop_band_full_price_load_share"], k["stance_cop_band_min_load_share"]
    return min(max((share - low) / (high - low), 0.0), 1.0) if loaded else 0.0


def _quality(foot_cop, pad_cop, guard, kwargs=None):
    k = {**DEFAULTS, **(kwargs or {})}
    if not guard > 0.0:
        return 0.0
    u = max(
        max(k["stance_cop_band_lower"] - foot_cop, 0.0) + max(foot_cop - k["stance_cop_band_upper"], 0.0),
        max(k["stance_cop_band_pad_lower"] - pad_cop, 0.0) + max(pad_cop - k["stance_cop_band_pad_upper"], 0.0),
    )
    return guard * math.exp(-((u / k["stance_cop_band_tolerance"]) ** 2))


def _expected(info, weight=0.30, kwargs=None):
    """The term from the env's own per-foot info readings, by the formula."""
    qualities = [
        _quality(info[f"{s}_cop_band_foot_cop"], info[f"{s}_cop_band_pad_cop"], info[f"{s}_cop_band_guard"], kwargs)
        for s in "rl"
    ]
    return -weight * (2.0 - sum(qualities)) / 2.0, qualities


def _pure_info(reading, gate, kwargs=None) -> dict:
    """Independent vectorized reference for the shared biped scorer and the env's info fields."""
    k = {**DEFAULTS, **ON, **(kwargs or {})}
    limb = reading.leg_force_mean
    share = limb / float(limb.sum()) if float(limb.sum()) > 0.0 else np.zeros_like(limb)
    guard = cop_band_load_guard(
        share,
        reading.foot_loaded,
        reading.pad_loaded,
        k["stance_cop_band_full_price_load_share"],
        k["stance_cop_band_min_load_share"],
    )
    reward, quality = reward_stance_cop_band(
        reading.foot_cop,
        reading.pad_cop,
        guard,
        (k["stance_cop_band_lower"], k["stance_cop_band_upper"]),
        (k["stance_cop_band_pad_lower"], k["stance_cop_band_pad_upper"]),
        k["stance_cop_band_tolerance"],
        k["stance_cop_band_weight"],
    )
    info = {
        "stance_cop_band_quality": float(np.mean(quality)),
        "reward_stance_cop_band": float(reward) if gate else 0.0,
    }
    for index, side in enumerate("rl"):
        info[f"{side}_cop_band_foot_cop"] = float(reading.foot_cop[index]) if reading.foot_loaded[index] else 0.0
        info[f"{side}_cop_band_pad_cop"] = float(reading.pad_cop[index]) if reading.pad_loaded[index] else 0.0
        info[f"{side}_cop_band_load_share"] = float(share[index])
        digit_share = float(reading.digit_share[index])
        info[f"{side}_cop_band_digit_share"] = digit_share if np.isfinite(digit_share) else 0.0
        info[f"{side}_cop_band_guard"] = float(guard[index])
        info[f"{side}_cop_band_counted"] = float(guard[index] >= 1.0)
        info[f"{side}_cop_band_quality"] = float(quality[index])
    return info


# ---------------------------------------------------------------------------------------------- an independent oracle
def _oracle(env, morphology):
    """Per foot, from the CURRENT data only, by a plain loop over data.contact with mj_contactForce (not the
    recorder's decode or bincount): the whole-foot CoP and its loaded flag, the pad CoP and its loaded flag, and the
    limb's floor force."""
    model, data = env.model, env.data
    out = []
    for index, foot in enumerate(morphology.feet):
        rotation = data.geom_xmat[foot.sole_geom].reshape(3, 3)
        origin = data.geom_xpos[foot.sole_geom]
        half_pad = float(model.geom_size[foot.sole_geom][foot.sole_forward_axis])
        force = moment = pad_force = pad_moment = 0.0
        pad_contact = False
        for i in range(data.ncon):
            contact = data.contact[i]
            g1, g2 = int(contact.geom1), int(contact.geom2)
            if morphology.is_floor[g1] == morphology.is_floor[g2]:
                continue
            other = g2 if morphology.is_floor[g1] else g1
            if not morphology.is_animal[other] or morphology.geom_foot[other] != index:
                continue
            wrench = np.zeros(6)
            mujoco.mj_contactForce(model, data, i, wrench)
            normal = float(wrench[0])
            forward = foot.sole_forward_sign * float((rotation.T @ (contact.pos - origin))[foot.sole_forward_axis])
            force += normal
            moment += normal * (forward - foot.ankle_forward_m)
            if other == foot.sole_geom:
                pad_force += normal
                pad_moment += normal * forward / half_pad
                pad_contact |= normal > 0.1
        middle = 0.5 * (foot.heel_line_m + foot.toe_line_m)
        half = 0.5 * (foot.toe_line_m - foot.heel_line_m)
        foot_cop = (moment / force - middle) / half if force > 1e-9 else float("nan")
        pad_cop = pad_moment / pad_force if pad_force > 1e-9 else float("nan")
        out.append(
            {
                "foot_cop": foot_cop,
                "foot_loaded": bool(np.isfinite(foot_cop) and force > 0.1),
                "pad_cop": pad_cop,
                "pad_loaded": bool(np.isfinite(pad_cop) and pad_contact),
                "force": force,
            }
        )
    return out


def _settled(kwargs, seed=3052):
    """An env stood SETTLE_STEPS zero-action steps from a seeded reset, and that state's qpos.

    On physics r13 seed 3052 stands well inside both bands, its feet unlike each other (right, left: whole-foot CoP
    -0.07, +0.20; pad CoP -0.41, -0.15).  Seed 3042, used through r12, stands its right foot at +0.399 on r13, on the
    band's toe edge."""
    env = TyrannosaurusRexAnatomicalEnv(**kwargs)
    env.reset(seed=seed)
    for _ in range(SETTLE_STEPS):
        env.step(np.zeros(15))
    return env, env.data.qpos.copy()


def _pose(env, base_qpos, edits, step=None):
    """Hand-pose: base_qpos plus joint offsets, zero velocity, forward kinematics; the record dropped and the step
    counter past the settle (or at ``step``) with a zero command.  Returns the reward info."""
    env.data.qpos[:] = base_qpos
    env.data.qvel[:] = 0.0
    for name, offset in edits.items():
        env.data.qpos[int(env.model.jnt_qposadr[env.model.joint(name).id])] += offset
    mujoco.mj_forward(env.model, env.data)
    env._invalidate_substep_aggregates()
    env._step_count = env.stance_width_settle_steps + 1 if step is None else step
    env._command = np.zeros_like(env._command)
    return env._get_reward_info(np.zeros(15))[1]


# ---------------------------------------------------------------------------------------------------- off by default
def test_the_option_defaults_to_off_and_is_an_opt_in_task_option():
    parameters = inspect.signature(TyrannosaurusRexAnatomicalEnv).parameters
    assert {key: parameters[key].default for key in OPTION_KEYS} == DEFAULTS
    assert ("stance_cop_band_weight", 0.0, OPTION_KEYS) in TyrannosaurusRexAnatomicalEnv.OPT_IN_TASK_KWARGS


def test_off_it_changes_no_reward_no_info_key_and_no_trajectory(off_kwargs):
    explicit_off = {**off_kwargs, "stance_cop_band_weight": 0.0, "stance_cop_band_lower": -0.2}
    rows = _pair(off_kwargs, explicit_off, 240)
    assert len(rows) == 240
    for (reward_a, info_a, qpos_a, _), (reward_b, info_b, qpos_b, _) in rows:
        assert _bytes(reward_a) == _bytes(reward_b) == _bytes(info_b["reward_total"])
        assert list(info_a) == list(info_b) and not BAND_INFO_KEYS & set(info_a)
        assert all(_bytes(info_a[k]) == _bytes(info_b[k]) for k in info_a if isinstance(info_a[k], float))
        np.testing.assert_array_equal(qpos_a, qpos_b)


def test_off_the_env_never_loads_the_band_reader(off_kwargs, monkeypatch):
    """The reader's import sits in _cop_band's body and runs only when the band is on."""
    monkeypatch.delitem(sys.modules, "environments.shared.floor_contact.step_cop", raising=False)
    env = TyrannosaurusRexAnatomicalEnv(**off_kwargs)
    try:
        env.reset(seed=3042)
        for _ in range(5):
            env.step(np.zeros(15))
        assert env._cop_band_reader is None
        assert "environments.shared.floor_contact.step_cop" not in sys.modules
    finally:
        env.close()


def test_off_it_moves_no_task_fingerprint_and_no_recorded_config(tmp_path, off_kwargs):
    base = stage_task_fingerprint(TYRANNOSAURUS_REX, "hold", env_kwargs=off_kwargs)
    explicit_off = {**off_kwargs, "stance_cop_band_weight": 0, "stance_cop_band_upper": 0.9}
    assert stage_task_fingerprint(TYRANNOSAURUS_REX, "hold", env_kwargs=explicit_off) == base
    assert not set(OPTION_KEYS) & set(base["env"])
    # Every stage that leaves it off keeps its committed fingerprint with the keys written out at off values.
    # Both live stages pay it through the stand block (decision D-D62).
    for entry in load_stage_manifest(TYRANNOSAURUS_REX).stages:
        env_kwargs = load_stage_config(TYRANNOSAURUS_REX, entry.reference)["env_kwargs"]
        stand = stand_weights_of(env_kwargs.get("command_config"))
        if entry.id in {"locomote", "follow_direction"}:
            assert stand["stance_cop_band_weight"] > 0.0 and env_kwargs.get("stance_cop_band_weight", 0.0) == 0.0
        if env_kwargs.get("stance_cop_band_weight", 0.0) == 0.0 and stand.get("stance_cop_band_weight", 0.0) == 0.0:
            written = {**env_kwargs, "stance_cop_band_weight": 0.0, "stance_cop_band_tolerance": 0.5}
            committed = stage_task_fingerprint(TYRANNOSAURUS_REX, entry.reference)
            assert stage_task_fingerprint(TYRANNOSAURUS_REX, entry.reference, env_kwargs=written) == committed, entry.id
    # On, the switch and every band setting are hashed, defaults included, and nothing else moves.
    on = stage_task_fingerprint(TYRANNOSAURUS_REX, "hold", env_kwargs={**off_kwargs, **ON})
    assert {k: v for k, v in on["env"].items() if k not in base["env"]} == {**DEFAULTS, **ON}
    assert {k: v for k, v in on["env"].items() if k in base["env"]} == base["env"]
    tighter = stage_task_fingerprint(
        TYRANNOSAURUS_REX, "hold", env_kwargs={**off_kwargs, **ON, "stance_cop_band_pad_upper": 0.6}
    )
    assert len({base["task_sha256"], on["task_sha256"], tighter["task_sha256"]}) == 3
    # stage_config.json records no off option's defaults; on, all eight keys.
    config = {**load_stage_config(TYRANNOSAURUS_REX, "hold"), "env_kwargs": off_kwargs}
    path = save_stage_config(
        tmp_path / "off", "hold", config, "PPO", env_class=TyrannosaurusRexAnatomicalEnv, model_id=TYRANNOSAURUS_REX
    )
    assert not set(OPTION_KEYS) & set(json.loads(path.read_text())["reward_weights"])
    config_on = {**config, "env_kwargs": {**off_kwargs, **ON}}
    path = save_stage_config(
        tmp_path / "on", "hold", config_on, "PPO", env_class=TyrannosaurusRexAnatomicalEnv, model_id=TYRANNOSAURUS_REX
    )
    recorded = json.loads(path.read_text())["reward_weights"]
    assert {key: recorded[key] for key in OPTION_KEYS} == {**DEFAULTS, **ON}


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"stance_cop_band_weight": -0.1}, "stance_cop_band_weight"),
        ({"stance_cop_band_weight": math.inf}, "stance_cop_band_weight"),
        ({"stance_cop_band_weight": math.nan}, "stance_cop_band_weight"),
        ({"stance_cop_band_lower": 0.5}, "stance_cop_band_lower"),
        ({"stance_cop_band_upper": -math.inf}, "stance_cop_band_lower"),
        ({"stance_cop_band_pad_lower": 0.7}, "stance_cop_band_pad_lower"),
        ({"stance_cop_band_tolerance": 0.0}, "stance_cop_band_tolerance"),
        ({"stance_cop_band_tolerance": math.inf}, "stance_cop_band_tolerance"),
        ({"stance_cop_band_min_load_share": 0.5}, "stance_cop_band_min_load_share"),
        ({"stance_cop_band_min_load_share": -0.1}, "stance_cop_band_min_load_share"),
        ({"stance_cop_band_min_load_share": 0.2}, "stance_cop_band_min_load_share"),  # under the ramp's lower end
        ({"stance_cop_band_full_price_load_share": 0.35}, "stance_cop_band_full_price_load_share"),  # no ramp
        ({"stance_cop_band_full_price_load_share": -0.01}, "stance_cop_band_full_price_load_share"),
        ({"stance_cop_band_full_price_load_share": math.nan}, "stance_cop_band_full_price_load_share"),
    ],
)
def test_invalid_values_fail_fast(kwargs, message):
    with pytest.raises(ValueError, match=message):
        TyrannosaurusRexAnatomicalEnv(**kwargs)


# ---------------------------------------------------------------------------------------------------- on: the reading
def test_on_the_reading_is_the_recorders_bit_for_bit(off_kwargs):
    """Every step of a 300-step noisy episode: each foot's whole-foot CoP is the recorder's trace (whole_foot_cop,
    the K2b reading) and the pad CoP its sole_cop, byte for byte, with the loaded flags the gate uses."""
    env = TyrannosaurusRexAnatomicalEnv(**off_kwargs, **ON)
    recorder = SubstepContactRecorder(env, Morphology.from_env(env, TYRANNOSAURUS_REX)).attach()
    try:
        env.reset(seed=3052)
        rng = np.random.default_rng(1)
        rows = []
        for _ in range(300):
            action = rng.uniform(-0.1, 0.1, 15)
            _, reward, terminated, truncated, info = env.step(action)
            recorder.end_step(action, reward)
            rows.append(info)
            if terminated or truncated:
                break
        trace = recorder.end_episode(terminated=terminated, truncated=truncated)
    finally:
        recorder.detach()
        env.close()
    assert len(rows) == 300
    _spanned, cop, loaded = whole_foot_cop(trace)
    pad = trace.sole_cop[:, :, 0]
    pad_loaded = np.isfinite(pad) & (trace.sole_contacts_mean > 0)
    seen_out = 0
    for step, info in enumerate(rows):
        for index, side in enumerate("rl"):
            assert _bytes(info[f"{side}_cop_band_foot_cop"]) == _bytes(cop[step, index] if loaded[step, index] else 0)
            assert _bytes(info[f"{side}_cop_band_pad_cop"]) == _bytes(
                pad[step, index] if pad_loaded[step, index] else 0
            )
            share = trace.leg_floor_mean[step, index] / trace.leg_floor_mean[step].sum()
            assert info[f"{side}_cop_band_load_share"] == pytest.approx(share, rel=1e-12)
            guard = _guard(share, loaded[step, index] and pad_loaded[step, index])
            assert info[f"{side}_cop_band_guard"] == pytest.approx(guard, rel=1e-12, abs=1e-15)
            seen_out += not -0.6 <= cop[step, index] <= 0.4
    assert seen_out > 20  # the noisy episode leaves the band, so the comparison covers paid steps


def test_on_it_matches_the_formula_and_an_independent_oracle_on_constructed_states(off_kwargs):
    """Hand-posed states from a settled stance: as stood (inside the band), the right hip swung back (SWUNG_HIP: the
    right foot's whole-foot CoP past the toe edge), the same hip swung 0.1 rad back (61% of the right foot's load on
    its digits: whole-foot CoP far past the toe edge, +1.30, pad CoP on its toe edge), and the right toes flexed 0.2 rad
    (half of it on the digits: whole-foot CoP +0.20, pad CoP -0.57, on opposite sides of the pad and each inside its
    band).  The readings match a plain mj_contactForce loop and the reward matches the formula."""
    env, base = _settled({**off_kwargs, **ON})
    try:
        morphology = Morphology.from_env(env, TYRANNOSAURUS_REX)
        toes = {f"r_toe_d{d}_joint": 0.2 for d in (2, 3, 4)}
        rewards = []
        for edits in ({}, SWUNG_HIP, {"r_hip_pitch": 0.1}, toes):
            info = _pose(env, base, edits)
            oracle = _oracle(env, morphology)
            for index, side in enumerate("rl"):
                assert info[f"{side}_cop_band_foot_cop"] == pytest.approx(oracle[index]["foot_cop"], abs=1e-9)
                assert info[f"{side}_cop_band_pad_cop"] == pytest.approx(oracle[index]["pad_cop"], abs=1e-9)
                share = oracle[index]["force"] / (oracle[0]["force"] + oracle[1]["force"])
                assert info[f"{side}_cop_band_load_share"] == pytest.approx(share, abs=1e-9)
                assert info[f"{side}_cop_band_counted"] == info[f"{side}_cop_band_guard"] == 1.0
            want, qualities = _expected(info)
            assert info["reward_stance_cop_band"] == pytest.approx(want, rel=1e-12, abs=1e-15)
            assert [info["r_cop_band_quality"], info["l_cop_band_quality"]] == pytest.approx(qualities, rel=1e-12)
            rewards.append(info["reward_stance_cop_band"])
        assert rewards[0] == 0.0  # the settled stance stands inside both bands
        assert -0.3 < rewards[1] < -0.01  # the right foot's CoP just past the toe edge
        assert rewards[2] < rewards[1]  # the digit-loaded right foot: far past it
        assert rewards[3] == 0.0 and info["r_cop_band_digit_share"] > 0.4  # digits loaded, both readings in band
        assert info["r_cop_band_pad_cop"] < -0.5 and info["r_cop_band_foot_cop"] > 0.1  # and the two far apart
    finally:
        env.close()


def test_the_gate_pays_nothing_at_or_before_the_settle_whatever_the_command(off_kwargs):
    """The settle gates the band; the command no longer does (decision D-D62): a live locomote stage pays the band at a
    zero command through its stand block (environments/shared/tests/test_walk_command_mechanism.py)."""
    env, base = _settled({**off_kwargs, **ON})
    try:
        edits = SWUNG_HIP
        paid = _pose(env, base, edits)
        assert paid["reward_stance_cop_band"] < 0.0
        for step in (0, 1, env.stance_width_settle_steps):
            info = _pose(env, base, edits, step=step)
            assert info["reward_stance_cop_band"] == 0.0
            assert info["stance_cop_band_quality"] == paid["stance_cop_band_quality"] < 1.0  # still reported
        _pose(env, base, edits)
        env._command = np.array([0.0, 0.1, 0.0], dtype=env._command.dtype)
        _, info = env._get_reward_info(np.zeros(15))
        assert info["stance_cop_band_quality"] < 1.0
        assert info["reward_stance_cop_band"] == pytest.approx(
            -env.stance_cop_band_weight * (1.0 - info["stance_cop_band_quality"]), rel=1e-12
        )
    finally:
        env.close()


def test_holds_own_band_is_centred_on_the_standing_animal():
    """The zero action, started without noise, carries its weight near the middle of hold.toml's band and pays nothing."""
    kwargs = {**load_stage_config(TYRANNOSAURUS_REX, "hold")["env_kwargs"], "reset_noise_scale": 0.0}
    env, _ = _settled(kwargs)
    try:
        for _ in range(100):
            *_, info = env.step(np.zeros(15))
            assert info["reward_stance_cop_band"] == pytest.approx(0.0, abs=1e-9)
        middle = 0.5 * (kwargs["stance_cop_band_lower"] + kwargs["stance_cop_band_upper"])
        for side in "rl":
            assert info[f"{side}_cop_band_foot_cop"] == pytest.approx(middle, abs=0.1)
    finally:
        env.close()


def test_on_it_changes_no_dynamics_and_adds_exactly_its_term(off_kwargs):
    rows = _pair(off_kwargs, {**off_kwargs, **ON}, 320)
    assert len(rows) == 320
    settle = off_kwargs.get("stance_width_settle_steps", 200)
    paid = 0
    for step, ((r_off, i_off, q_off, _), (r_on, i_on, q_on, _)) in enumerate(rows, start=1):
        np.testing.assert_array_equal(q_off, q_on)  # the reader only copies: the trajectory is untouched
        assert set(i_on) - set(i_off) == BAND_INFO_KEYS
        assert _bytes(r_on) == _bytes(r_off + i_on["reward_stance_cop_band"]) == _bytes(i_on["reward_total"])
        if step <= settle:
            assert i_on["reward_stance_cop_band"] == 0.0 and _bytes(r_on) == _bytes(r_off)
        else:
            assert i_on["reward_stance_cop_band"] == pytest.approx(_expected(i_on)[0], rel=1e-12, abs=1e-15)
            paid += i_on["reward_stance_cop_band"] < 0.0
    assert paid > 0


# --------------------------------------------------------------------------------------------------- on: the arithmetic
def _kept_readings(env) -> list:
    """Every reading the env's reward takes from its band reader, in order (the reader's method wrapped)."""
    reader, kept = env._cop_band(), []
    read = reader.reading

    def keep(*args):
        kept.append(read(*args))
        return kept[-1]

    reader.reading = keep
    return kept


@pytest.mark.parametrize(
    "ramp",
    [{}, {"stance_cop_band_full_price_load_share": 0.10, "stance_cop_band_min_load_share": 0.49}],
    ids=["defaults", "a wide load ramp"],
)
def test_on_the_env_computes_the_pure_functions_values_byte_for_byte(off_kwargs, ramp):
    """Compare every band value in a noisy rollout against the array formula on the same readings."""
    kwargs = {**off_kwargs, **ON, **ramp, "stance_width_settle_steps": 10}
    env = TyrannosaurusRexAnatomicalEnv(**kwargs)
    try:
        kept = _kept_readings(env)
        env.reset(seed=3081)
        rng = np.random.default_rng(3081)
        rows = []
        for _ in range(300):
            before = len(kept)
            _, _, terminated, truncated, info = env.step(rng.uniform(-0.2, 0.2, 15))
            assert len(kept) == before + 1  # one reading a step, the one the reward took
            gate = env._step_count > env.stance_width_settle_steps
            rows.append((info, _pure_info(kept[-1], gate, kwargs)))
            if terminated or truncated:
                break
    finally:
        env.close()
    for info, want in rows:
        for key in sorted(BAND_INFO_KEYS):
            assert type(info[key]) is float and _bytes(info[key]) == _bytes(want[key]), (key, info[key], want[key])
    guard = np.array([[info[f"{side}_cop_band_guard"] for side in "rl"] for info, _ in rows])
    quality = np.array([[info[f"{side}_cop_band_quality"] for side in "rl"] for info, _ in rows])
    assert (guard == 0.0).sum() > 5 and (guard == 1.0).sum() > 5 and ((guard > 0.0) & (guard < 1.0)).sum() > 20
    assert ((guard > 0.0) & (quality < guard)).sum() > 20  # feet out of the band, so the Gaussian is read


def _reading(foot_cop, pad_cop, limb, foot_loaded=(True, True), pad_loaded=(True, True), digit_share=(0.2, 0.2)):
    """A reading built by hand, per foot (right, left): whole-foot and pad CoP, limb force (N), loaded flags."""
    return StepCopReading(
        foot_cop=np.array(foot_cop, dtype=np.float64),
        foot_loaded=np.array(foot_loaded),
        pad_cop=np.array(pad_cop, dtype=np.float64),
        pad_loaded=np.array(pad_loaded),
        leg_force_mean=np.array(limb, dtype=np.float64),
        leg_force_max=np.array(limb, dtype=np.float64),
        digit_share=np.array(digit_share, dtype=np.float64),
        substeps=5,
    )


NAN = math.nan


@pytest.mark.parametrize(
    ("reading", "guards"),
    [
        (_reading((0.1, 0.0), (0.1, 0.0), (25.0, 75.0)), (0.0, 1.0)),
        (_reading((0.1, 0.0), (0.1, 0.0), (35.0, 65.0)), (1.0, 1.0)),
        (_reading((-0.9, 0.0), (0.1, 0.0), (30.0, 70.0)), None),
        (_reading((-0.9, 0.7), (-0.5, 0.2), (400.0, 400.0)), (1.0, 1.0)),
        (_reading((-0.5, 0.0), (-0.9, 0.7), (400.0, 400.0)), (1.0, 1.0)),
        (_reading((NAN, 0.0), (NAN, 0.0), (0.0, 800.0), (False, True), (False, True), (NAN, 0.2)), (0.0, 1.0)),
        (_reading((0.9, 0.0), (NAN, 0.0), (300.0, 500.0), (True, True), (False, True), (1.0, 0.2)), (0.0, 1.0)),
        (_reading((NAN, NAN), (NAN, NAN), (0.0, 0.0), (False, False), (False, False), (NAN, NAN)), (0.0, 0.0)),
    ],
    ids=[
        "share 0.25, the ramp's foot",
        "share 0.35, its top",
        "share 0.30, out of the band",
        "out of the band at the heel and the toe",
        "pads out of their band",
        "an unloaded foot",
        "a foot off its pad",
        "airborne",
    ],
)
def test_on_the_env_computes_the_pure_functions_values_on_constructed_readings(off_kwargs, reading, guards):
    """The same pin on readings built by hand and fed to the env's own reward section: a share exactly at either end
    of the ramp and between, feet and pads out of their bands at either edge, an unloaded foot (NaN readings), a foot
    off its pad and a step with no load at all.  Every value is finite, and counted is 1 only at a guard of 1."""
    env = TyrannosaurusRexAnatomicalEnv(**off_kwargs, **ON)
    try:
        env.reset(seed=3042)
        env._cop_band().reading = lambda *args: reading
        info = _pose(env, env.data.qpos.copy(), {})
    finally:
        env.close()
    want = _pure_info(reading, True)
    for key in sorted(BAND_INFO_KEYS):
        assert type(info[key]) is float and _bytes(info[key]) == _bytes(want[key]), (key, info[key], want[key])
        assert math.isfinite(info[key]), key
    guard = (info["r_cop_band_guard"], info["l_cop_band_guard"])
    if guards is None:  # share 0.30: on the ramp
        assert 0.0 < guard[0] < 1.0 == guard[1]
    else:
        assert guard == guards
    assert [info[f"{side}_cop_band_counted"] for side in "rl"] == [float(value == 1.0) for value in guard]


def test_on_the_env_loads_no_gait_curriculum_or_registry_module_at_run_time():
    """No species env module imports the gait package, and a band-on env loads none of it at run time either: it
    builds its morphology from its own class's FOOT_SUPPORT (floor_contact.morphology.entry_from_support), not through
    support_entry, which would load the registry. A fresh interpreter on this checkout excludes imports from
    other tests."""
    root = str(Path(__file__).resolve().parents[3])
    code = (
        "import os, sys\n"
        f"sys.path.insert(0, {root!r})\n"
        "import numpy as np\n"
        "import environments\n"
        f"assert os.path.realpath(environments.__file__).startswith({root!r} + os.sep), environments.__file__\n"
        "from environments.tyrannosaurus_rex.anatomical.env import TyrannosaurusRexAnatomicalEnv\n"
        "env = TyrannosaurusRexAnatomicalEnv(stance_cop_band_weight=0.3)\n"
        "env.reset(seed=3042)\n"
        "for _ in range(3):\n"
        "    info = env.step(np.zeros(15))[4]\n"
        "assert 'reward_stance_cop_band' in info\n"
        "layers = ('gait', 'curriculum', 'reporting', 'species_registry', 'train_base')\n"
        "print(sorted(m for m in sys.modules if m.startswith('environments.shared.') and m.split('.')[2] in layers))\n"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=300, cwd=root)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip().splitlines()[-1] == "[]", result.stdout


# ---------------------------------------------------------------------------------------------------- on: the golden
#: The reward runs the shared floor-contact reduction (floor_contact/), which no task fingerprint hashes, so a change
#: to it would move the reward with no fingerprint move (the design's risk 5).  This pins it: a 60-step
#: band-on rollout from a seeded reset under uniform(-0.2, 0.2) actions, with the gate open from step 11
#: (stance_width_settle_steps 10), so the spawn transient's lifted, light and off-pad feet are read and 50 steps are
#: paid.  Per band info key: the sha256 of its per-step values quantized to 6 decimals (the digest snapshot's portable
#: rounding; negative zero folded to zero).  Stepping crosses the solver, so it compares only under this MuJoCo.
#: Re-pin from the failure message's digests only with a change that is meant to move the band's readings, and say
#: which keys moved.  Re-pinned once, for the load guard's ramp (decision 3a): the guard keys are new, and the
#: quality and reward keys moved on the 16 foot-steps whose share lies in (0.25, 0.35), 14 of them paid; the counted
#: keys (1 only at a guard of 1, the prototype's counted rule), foot CoP, pad CoP, load share and digit share kept
#: the prototype's digests (and their bytes).  Re-pinned a second time for physics r10 (D-D44; the r10 round's
#: decision D19 (a)), the band's code unchanged: every key moved, the r10 plant's settled stance standing further back
#: on its feet.  The same rollout on r10 still reads 2 lifted, 12 light and 1 off-pad foot-steps (guard 0), pays its
#: 50 open steps and puts 22 foot-steps on the load guard's ramp (16 on r9).  The 6-decimal digests do not see a 1-ulp
#: change: the 300-step test pins the env's values to the pure functions byte for byte.
#: On r11, redistributing hindlimb length and widening the lateral digits alters the contact moments and
#: measured limb loads. All band keys move. The same 60 steps cover 20 ramp foot-steps and 50 paid steps.
#: Re-pinned for physics r12 (the 0.2 kg head_bite box removed from the skull with the hunt, decision D-D59), the
#: band's code unchanged: the lighter head stands the statue further back, and every key but the two counted ones
#: moves.  The same 60 steps still cover 20 ramp foot-steps (15 at guard 0) and 50 paid steps.
#: Re-pinned for physics r13 (the adult's proportions, decision D-D85), the band's code unchanged: every key moves.
#: The body rocks more on its feet under the same actions: the 60 steps now read 1 lifted, 34 light and 3 off-pad
#: foot-steps (38 at guard 0), 11 ramp foot-steps and 50 paid steps.
GOLDEN_MUJOCO = "3.10.0"
GOLDEN_STEPS = 60
GOLDEN = {
    "l_cop_band_counted": "561f900441739a628f72941933405a52c3b17ad08e795ae3001e767bfc55520e",
    "l_cop_band_digit_share": "66b5310de01db2508d0a8e5bfe8f9bd7d9119ff2b7dbcd179663c62ce6742aa9",
    "l_cop_band_foot_cop": "82c057021858f8f54a02933463c02eb1fad451470854be0eeda8f21758693c4f",
    "l_cop_band_guard": "1fae23224da54da1c5cadd94e22a0249d1414040b73f5ede230eb70ab682dcef",
    "l_cop_band_load_share": "9cc69a056b6bb55f22a8270aed353b8e43e3284998dba0a4ab6736b3c1b7fe18",
    "l_cop_band_pad_cop": "9885a58385f3abfd832ea1469825408d9ca65a6d13d2828ce2b52089b0269bf3",
    "l_cop_band_quality": "00dd35e70a2618dab7d0a06cc48c34dc45046e48591996ca0542251738b0df1a",
    "r_cop_band_counted": "98f5fbb22bd73582800439eb30a0c0edffa60f241d2e4c42f4c908358f6f7e6f",
    "r_cop_band_digit_share": "17ef7a4de95cfd6f8aaaded90011fc31d24908fb0945d416be71603ec2f501ee",
    "r_cop_band_foot_cop": "7329adfc1bae4a06a89650ff93c4b7d4ebd210601ccedfff20d7cd69bdf063e8",
    "r_cop_band_guard": "9c235e3e69d51a421c853a3a5993b5c0290476c197617bab0624cbe445306880",
    "r_cop_band_load_share": "5645c64bfb738c49fbea06e7cc5c767eb12ec4e6c42b22f98d4916ea6b31a982",
    "r_cop_band_pad_cop": "48697d925540c9b6403794ad593e4c72a3dd2b01a10a6e7aae8ef36f66ba342f",
    "r_cop_band_quality": "121e047c54e0969c35c442a8f85a93ee6bb848ccea01df0e9c124065dd939f39",
    "reward_stance_cop_band": "d294cd56f1aaadedd117417c1a6bf3f08b3e8d517ba3bc795556a6aed55c11be",
    "stance_cop_band_quality": "d7f762529e4cc274bb5b5f4d0cb21c360e824070f5044af9df617ffa2e40e8ae",
}


def _golden_rows(kwargs) -> list[dict]:
    """The golden rollout's band info, step by step (``kwargs``: the band-off hold kwargs)."""
    env = TyrannosaurusRexAnatomicalEnv(**{**kwargs, **ON, "stance_width_settle_steps": 10})
    try:
        env.reset(seed=3052)
        rng = np.random.default_rng(3052)
        rows = []
        for _ in range(GOLDEN_STEPS):
            _, _, terminated, truncated, info = env.step(rng.uniform(-0.2, 0.2, 15))
            rows.append({key: info[key] for key in sorted(BAND_INFO_KEYS)})
            if terminated or truncated:
                break
        return rows
    finally:
        env.close()


def _golden_digests(rows) -> dict[str, str]:
    digests = {}
    for key in sorted(BAND_INFO_KEYS):
        values = np.round(np.array([row[key] for row in rows], dtype=np.float64), 6) + 0.0
        digests[key] = hashlib.sha256(values.tobytes()).hexdigest()
    return digests


def test_the_shared_reduction_is_pinned_by_a_golden_band_on_rollout(off_kwargs):
    if mujoco.__version__ != GOLDEN_MUJOCO:
        pytest.skip(f"the golden steps the solver: running mujoco {mujoco.__version__} != {GOLDEN_MUJOCO}")
    rows = _golden_rows(off_kwargs)
    assert len(rows) == GOLDEN_STEPS
    paid = [row["reward_stance_cop_band"] for row in rows]
    assert sum(value < 0.0 for value in paid) == 50  # the gate opens after step 10, and every open step pays
    counted = np.array([[row["r_cop_band_counted"], row["l_cop_band_counted"]] for row in rows])
    quality = np.array([[row["r_cop_band_quality"], row["l_cop_band_quality"]] for row in rows])
    assert (counted == 0.0).any() and ((quality > 0.0) & (quality < 1.0)).any()  # guards and the slope both read
    guard = np.array([[row["r_cop_band_guard"], row["l_cop_band_guard"]] for row in rows])
    assert ((guard > 0.0) & (guard < 1.0)).sum() == 11  # the load guard's ramp on r13 (20 on r11 and r12)
    digests = _golden_digests(rows)
    moved = sorted(key for key in GOLDEN.keys() | digests.keys() if GOLDEN.get(key) != digests.get(key))
    assert moved == [], f"the band's readings moved ({moved}): {digests}"


#: The rollout reads no contact near the reduction's thresholds, so it would not see an edit of one (measured: the
#: contact threshold 0.1 -> 0.11 N and the 1e-9 N load rule -> 1e-3 N both leave it unmoved).  This second pin feeds
#: the pure reduction synthetic contacts that straddle each one: no physics step, so no solver dependence.  Per output:
#: the sha256 of its values quantized to 12 decimals, NaN canonicalized.
REDUCTION_GOLDEN = {
    "classify": "9e628d6fd06a3b18eeef39fb43c05f5af10198b47516924d8e529821a9d31a6b",
    "leg_force": "4772050c8eb3258d94f5b3c9001c54a353b524374da604a57ce64f4f21646ee8",
    "support_force": "dd9b9be2153360b564722b91fef8414ab22d120242a300eda04800622940cae8",
    "sole_cop": "610cf0a562370dc9d40a8651d378314b75740fb7a13e9f4ca267042491e4ffcc",
    "foot_cop": "cf0c78b9a3cdc4bffb8853482de99ccf0a11b221a67602bb38132e99b1a50e31",
    "normalized": "51fa6142b8f13b3d451c250a39757b945c4d0897b4d32982787819b333d1840c",
    "decoded": "88cef0ab4c9954e179ca214f5fa2c2a6fda8d04df7abc01db2b239dbf78d40cc",
}


def _synthetic_reduction() -> dict[str, np.ndarray]:
    """Two steps of two substeps on two feet (floor 0; right sole 1 and digit 2; left sole 3 and digit 4; a body
    geom 5; a prop 6).  Step 0: a right sole contact at 0.105 N (CONTACT_THRESHOLD_N 0.1), the left limb's largest
    substep force 0.104 N, a digit contact with its geoms in floor-second order, a body and a prop on the floor and a
    sole on the other sole.  Step 1: the right foot carries nothing, the left only 5e-4 N on its digit (the 1e-9 N
    load rule).  The left sole is turned 90 degrees about z.  Plus the normal-force decode, pyramidal and elliptic."""
    morphology = SimpleNamespace(
        is_floor=np.array([1, 0, 0, 0, 0, 0, 0], dtype=bool),
        is_animal=np.array([0, 1, 1, 1, 1, 1, 0], dtype=bool),
        geom_foot=np.array([-1, 0, 0, 1, 1, -1, -1]),
        geom_support=np.array([-1, 0, 1, 2, 3, -1, -1]),
    )
    feet = [
        SimpleNamespace(
            side=side, sole_forward_axis=0, sole_forward_sign=1.0, sole_lateral_axis=1, sole_lateral_sign=1.0
        )
        for side in "RL"
    ]
    rows = [  # (substep of the episode, geom1, geom2, normal force, world point)
        (0, 0, 1, 0.105, (0.03, 0.01, 0.0)),
        (0, 2, 0, 0.3, (0.09, -0.005, 0.0)),
        (0, 0, 3, 0.104, (0.02, 0.33, 0.0)),
        (0, 0, 5, 1.0, (0.5, 0.0, 0.4)),
        (0, 0, 6, 2.0, (1.0, 1.0, 0.0)),
        (0, 1, 3, 0.5, (0.0, 0.15, 0.0)),
        (1, 0, 1, 0.2, (-0.01, 0.02, 0.0)),
        (1, 4, 0, 0.05, (-0.03, 0.4, 0.0)),
        (2, 0, 4, 3e-4, (-0.02, 0.41, 0.0)),
        (3, 0, 4, 2e-4, (-0.01, 0.41, 0.0)),
    ]
    substep_of = np.array([row[0] for row in rows])
    geoms = np.array([row[1:3] for row in rows])
    normal = np.array([row[3] for row in rows])
    points = np.array([row[4] for row in rows])
    turned = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    pose = np.tile(np.concatenate([[0.0, 0.0, 0.0], np.eye(3).ravel(), [0.0, 0.3, 0.0], turned.ravel()]), (4, 1))
    pose = pose.reshape(4, 2, 12)
    other, on_floor, foot, leg_on_floor = reduction.classify_floor_contacts(cast(Morphology, morphology), geoms)
    leg = reduction.per_substep_force(substep_of, normal, leg_on_floor, foot, 2, 2, 2)
    support_index = np.where(leg_on_floor, morphology.geom_support[other], -1)
    support = reduction.per_substep_force(substep_of, normal, support_index >= 0, support_index, 4, 2, 2)
    on_sole = leg_on_floor & (other == np.array([1, 3, -2])[foot])
    half_size = [np.array([0.07, 0.04, 0.01])] * 2
    sole_cop = reduction.sole_cop_steps(feet, half_size, pose, substep_of, foot, on_sole, points, normal, 2, 2)
    ankle_forward = np.array([0.02, -0.01])
    foot_cop = reduction.whole_foot_cop_steps(
        feet, ankle_forward, pose, substep_of, foot, leg_on_floor, points, normal, 2, 2
    )
    span = np.array([[-0.05, 0.09], [-0.06, 0.08]])
    spanned, cop, loaded = reduction.normalized_foot_cop(foot_cop, leg.max(axis=1), span)
    contact = SimpleNamespace(efc_address=np.array([0, 4, -1, 8]), dim=np.array([3, 3, 3, 1]))
    efc_force = np.array([0.5, 0.25, 0.125, 0.0625, 1.0, 2.0, 0.5, 0.25, 3.0])
    decoded = []
    for cone, condims in ((0, [3, 3]), (0, [3, 1]), (1, [3, 3])):
        model = SimpleNamespace(opt=SimpleNamespace(cone=cone), geom_condim=np.array(condims), npair=0)
        elliptic, edge_offsets = reduction.decode_settings(model)
        decoded.append(reduction.decode_normal_forces(contact, efc_force, elliptic=elliptic, edge_offsets=edge_offsets))
    return {
        "classify": np.stack([other, on_floor, foot, leg_on_floor]),
        "leg_force": leg,
        "support_force": support,
        "sole_cop": sole_cop,
        "foot_cop": foot_cop,
        "normalized": np.stack([np.broadcast_to(spanned, cop.shape), cop, loaded]),
        "decoded": np.stack(decoded),
    }


def _reduction_digest(values) -> str:
    values = np.asarray(values, dtype=np.float64)
    values = np.where(np.isnan(values), np.nan, np.round(values, 12) + 0.0)
    return hashlib.sha256(values.tobytes()).hexdigest()


def test_the_shared_reduction_is_pinned_on_contacts_that_straddle_its_thresholds():
    outputs = _synthetic_reduction()
    loaded = outputs["normalized"][2]
    assert loaded.tolist() == [[1.0, 1.0], [0.0, 0.0]]  # the 0.104 N limb is loaded at 0.1 N, the 5e-4 N one is not
    assert np.isnan(outputs["foot_cop"][1, 0]) and np.isfinite(outputs["foot_cop"][1, 1])  # 5e-4 N passes 1e-9 N
    digests = {name: _reduction_digest(values) for name, values in outputs.items()}
    moved = sorted(
        name for name in REDUCTION_GOLDEN.keys() | digests.keys() if REDUCTION_GOLDEN.get(name) != digests.get(name)
    )
    assert moved == [], f"the shared reduction's outputs moved ({moved}): {digests}"


#: The band's reader runs the shared reduction's rules and arithmetic in one fused pass per step (floor_contact/
#: step_cop.py), so it is pinned to the shared functions themselves, byte for byte, on synthetic steps of two substeps
#: (the geoms of _synthetic_reduction).  Step 1: a right sole contact at 0.105 N (CONTACT_THRESHOLD_N 0.1), a right
#: digit contact in floor-second order, one without constraint rows (efc_address -1), a left sole contact at 0.0999 N
#: and the left limb's largest substep force 0.104 N (its digit), a body and a prop on the floor, a sole on the other
#: sole.  Step 2: the right foot carries 4e-10 N (the 1e-9 N load rule: no CoP), the left 5e-4 N on its digit (a CoP,
#: not loaded).  Step 3: an empty substep, then the right sole alone at 0.1 N.  Each sole moves between substeps; the
#: left one is turned 90 degrees about z. Step 4 grows the contact count mid-step. Step 5 is entirely airborne.
FUSED_STEPS: tuple[Any, ...] = (
    (  # (geom1, geom2, normal force, world point), per substep
        [
            (0, 1, 0.105, (0.03, 0.01, 0.0)),
            (2, 0, 0.3, (0.09, -0.005, 0.0)),
            (0, 2, None, (0.08, 0.0, 0.0)),
            (0, 3, 0.0999, (0.02, 0.33, 0.0)),
            (0, 5, 1.0, (0.5, 0.0, 0.4)),
            (0, 6, 2.0, (1.0, 1.0, 0.0)),
            (1, 3, 0.5, (0.0, 0.15, 0.0)),
        ],
        [(0, 1, 0.2, (-0.01, 0.02, 0.0)), (4, 0, 0.104, (-0.03, 0.4, 0.0))],
    ),
    ([(0, 4, 3e-4, (-0.02, 0.41, 0.0)), (0, 1, 4e-10, (0.01, 0.0, 0.0))], [(0, 4, 2e-4, (-0.01, 0.41, 0.0))]),
    ([], [(0, 1, 0.1, (0.01, 0.005, 0.0))]),
    ([(0, 3, 0.8, (0.0, 0.34, 0.0))], [(0, 1, 0.23, (0.03, 0.0, 0.0))] * 131),
    ([], []),
)


def _fused_scene(cone, condims):
    """The synthetic morphology, a model with ``cone`` and per-geom ``condims``, and per step and substep the data the
    reader copies (a contact's constraint rows decode to its normal force; None: no rows)."""
    morphology = SimpleNamespace(
        is_floor=np.array([1, 0, 0, 0, 0, 0, 0], dtype=bool),
        is_animal=np.array([0, 1, 1, 1, 1, 1, 0], dtype=bool),
        geom_foot=np.array([-1, 0, 0, 1, 1, -1, -1]),
        geom_support=np.array([-1, 0, 1, 2, 3, -1, -1]),
        support_geom_ids=(1, 2, 3, 4),
        support_geom_foot=(0, 0, 1, 1),
        n_feet=2,
        feet=[
            SimpleNamespace(
                side=side,
                sole_geom=sole,
                sole_forward_axis=0,
                sole_forward_sign=1.0,
                sole_lateral_axis=1,
                sole_lateral_sign=1.0,
                ankle_forward_m=ankle,
                heel_line_m=heel,
                toe_line_m=toe,
            )
            for side, sole, ankle, heel, toe in (("R", 1, 0.02, -0.05, 0.09), ("L", 3, -0.01, -0.06, 0.08))
        ],
    )
    model = SimpleNamespace(
        opt=SimpleNamespace(cone=cone),
        geom_condim=np.array(condims),
        npair=0,
        geom_size=np.tile([0.07, 0.04, 0.01], (7, 1)),
    )
    turned = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    steps = []
    for rows in FUSED_STEPS:
        substeps = []
        for substep, contacts in enumerate(rows):
            geom_xpos = np.zeros((7, 3))
            geom_xpos[1] = (0.002 * substep, 0.0, 0.001)
            geom_xpos[3] = (-0.001 * substep, 0.3, 0.0)
            geom_xmat = np.tile(np.eye(3).ravel(), (7, 1))
            geom_xmat[3] = turned.ravel()
            address, dim, efc_force = [], [], []
            for geom1, geom2, force, _point in contacts:
                condim = int(max(condims[geom1], condims[geom2]))
                dim.append(condim)
                if force is None:
                    address.append(-1)
                    continue
                address.append(len(efc_force))
                edges = 1 if (cone == 1 or condim == 1) else 2 * (condim - 1)
                efc_force += [force] + [0.1 * force] * (condim - 1) if edges == 1 else [force / edges] * edges
            contact = SimpleNamespace(
                geom=np.array([c[:2] for c in contacts], dtype=np.int32).reshape(-1, 2),
                pos=np.array([c[3] for c in contacts], dtype=np.float64).reshape(-1, 3),
                efc_address=np.array(address, dtype=np.int32),
                dim=np.array(dim, dtype=np.int32),
            )
            substeps.append(
                SimpleNamespace(
                    ncon=len(contacts),
                    contact=contact,
                    efc_force=np.array(efc_force),
                    geom_xpos=geom_xpos,
                    geom_xmat=geom_xmat,
                )
            )
        steps.append(substeps)
    return morphology, model, steps


def _shared_reading(morphology, model, substeps) -> dict[str, np.ndarray]:
    """One step read by the shared reduction functions, as the recorder runs them (``SubstepContactRecorder._reduce``
    and pad_telemetry's loaded rule), for the step's ``substeps``."""
    feet, n_feet = morphology.feet, morphology.n_feet
    elliptic, edge_offsets = reduction.decode_settings(model)
    counts = [data.ncon for data in substeps]
    present = [data for data in substeps if data.ncon]
    normal = np.concatenate(
        [np.zeros(0)]
        + [
            reduction.decode_normal_forces(d.contact, d.efc_force, elliptic=elliptic, edge_offsets=edge_offsets)
            for d in present
        ]
    )
    geoms = np.concatenate([np.zeros((0, 2), dtype=np.int64)] + [d.contact.geom.astype(np.int64) for d in present])
    points = np.concatenate([np.zeros((0, 3))] + [d.contact.pos for d in present])
    substep_of = np.repeat(np.arange(len(substeps)), counts)
    other, _on_floor, foot, leg_on_floor = reduction.classify_floor_contacts(morphology, geoms)
    leg = reduction.per_substep_force(substep_of, normal, leg_on_floor, foot, n_feet, 1, len(substeps))
    support_index = np.where(leg_on_floor, morphology.geom_support[other], -1)
    support = reduction.per_substep_force(substep_of, normal, support_index >= 0, support_index, 4, 1, len(substeps))
    on_sole = leg_on_floor & (other == np.array([1, 3, -2])[foot])
    loaded = on_sole & (normal > reduction.CONTACT_THRESHOLD_N)
    sole_contacts = np.bincount(foot[loaded], minlength=n_feet)
    soles = [1, 3]
    pose = np.stack([np.concatenate([d.geom_xpos[soles], d.geom_xmat[soles]], axis=1) for d in substeps])
    half_size = [model.geom_size[sole] for sole in soles]
    sole_cop = reduction.sole_cop_steps(
        feet, half_size, pose, substep_of, foot, on_sole, points, normal, 1, len(substeps)
    )
    ankle_forward = np.array([spec.ankle_forward_m for spec in feet])
    foot_cop_m = reduction.whole_foot_cop_steps(
        feet, ankle_forward, pose, substep_of, foot, leg_on_floor, points, normal, 1, len(substeps)
    )
    span = np.array([[spec.heel_line_m, spec.toe_line_m] for spec in feet])
    _spanned, foot_cop, foot_loaded = reduction.normalized_foot_cop(foot_cop_m, leg.max(axis=1), span)
    limb = leg.mean(axis=1)[0]
    digits = np.array([[0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]]) @ support.mean(axis=1)[0]
    with np.errstate(invalid="ignore", divide="ignore"):
        digit_share = np.where(limb > 0, digits / np.where(limb > 0, limb, 1.0), np.nan)
    return {
        "foot_cop": foot_cop[0],
        "foot_loaded": foot_loaded[0],
        "pad_cop": sole_cop[0, :, 0],
        "pad_loaded": np.isfinite(sole_cop[0, :, 0]) & (sole_contacts > 0),
        "leg_force_mean": limb,
        "leg_force_max": leg.max(axis=1)[0],
        "digit_share": digit_share,
    }


@pytest.mark.parametrize(
    "cone, condims",
    [(1, [3] * 7), (0, [3] * 7), (0, [3, 3, 3, 3, 3, 1, 3])],
    ids=["elliptic", "pyramidal", "per-contact decode"],
)
def test_the_fused_reader_is_the_shared_reduction_on_contacts_that_straddle_its_thresholds(cone, condims):
    from environments.shared.floor_contact.step_cop import StepFootCop

    morphology, model, steps = _fused_scene(cone, condims)
    reader = StepFootCop(SimpleNamespace(model=model, frame_skip=2), morphology)
    readings = []
    for step, substeps in enumerate(steps, start=1):
        expected = _shared_reading(morphology, model, substeps)
        for substep, data in enumerate(substeps):
            reader.record(model, data, step, substep)
            # MuJoCo reuses these arrays immediately after the hook returns.
            data.contact.geom.fill(0)
            data.contact.pos.fill(0)
            data.contact.efc_address.fill(-1)
            data.efc_force.fill(0)
            data.geom_xpos.fill(0)
            data.geom_xmat.fill(0)
        reading = reader.reading(step, model, substeps[-1])
        assert reading.substeps == len(substeps)
        readings.append((reading, expected))
    # A different step and a hand pose at the same step both require a fresh instantaneous reading.
    _, _, fresh = _fused_scene(cone, condims)
    readings.append((reader.reading(99, model, fresh[0][0]), _shared_reading(morphology, model, fresh[0][:1])))
    reader.record(model, fresh[0][0], 1, 0)
    reader.forget()
    readings.append((reader.reading(1, model, fresh[0][1]), _shared_reading(morphology, model, fresh[0][1:])))
    assert readings[-2][0].substeps == readings[-1][0].substeps == 1
    # Check after all the writes so a reused buffer cannot silently mutate a previous reading.
    for fused, shared in readings:
        for name, want in shared.items():
            got = getattr(fused, name)
            assert got.dtype == want.dtype and got.tobytes() == want.tobytes(), (name, got, want)
    (first, _), (second, _), (third, _) = readings[:3]
    assert first.pad_loaded.tolist() == [True, False]  # a 0.105 N sole contact passes 0.1 N, a 0.0999 N one does not
    assert first.foot_loaded.tolist() == [True, True]  # the 0.104 N limb is loaded at 0.1 N
    assert np.isnan(second.foot_cop[0]) and np.isnan(second.pad_cop[0])  # 4e-10 N: under the 1e-9 N load rule
    assert np.isfinite(second.foot_cop[1]) and not second.foot_loaded[1]  # 5e-4 N: a CoP, not loaded
    assert np.isfinite(third.foot_cop[0]) and not third.foot_loaded[0] and not third.pad_loaded[0]  # 0.1 N: not above


# ---------------------------------------------------------------------------------------------------- on: the guards
def test_guard_1_a_lifted_foot_pays_the_maximum(off_kwargs):
    """The right hip swung 0.3 rad forward lifts the right foot off the floor: it is not counted and pays the full
    per-foot price (0.30 / 2), whatever its readings; the left foot carries everything and stands in the band."""
    env, base = _settled({**off_kwargs, **ON})
    try:
        info = _pose(env, base, {"r_hip_pitch": -0.3})
        oracle = _oracle(env, Morphology.from_env(env, TYRANNOSAURUS_REX))
        assert oracle[0]["force"] == 0.0 and not oracle[0]["foot_loaded"]
        assert info["r_cop_band_guard"] == info["r_cop_band_counted"] == info["r_cop_band_quality"] == 0.0
        assert info["r_cop_band_foot_cop"] == 0.0 and info["r_cop_band_load_share"] == 0.0
        assert info["l_cop_band_guard"] == info["l_cop_band_counted"] == info["l_cop_band_quality"] == 1.0
        assert info["reward_stance_cop_band"] == pytest.approx(-0.15, abs=1e-15)
    finally:
        env.close()


def test_guard_1_a_lightly_loaded_foot_pays_by_the_load_ramp(off_kwargs):
    """Rolling the left hip 0.042 rad inward leaves the right foot about 42% of the limbs' load.  Its guard factor is
    1 on the default ramp (0.25 -> 0.35), about 0.87 on a 0.25 -> 0.45 ramp, and 0 on a 0.44 -> 0.45 ramp, where it
    pays the full per-foot price: the lighter the foot against the ramp, the higher the price.  The quality is the
    guard times the band's Gaussian.  Both feet stand inside both bands here (right whole-foot CoP -0.07, pad -0.40),
    so the Gaussian is 1 and the quality is the guard factor alone.  Through physics r12 the pose was the right ankle
    opened 0.06 rad, which on r13 leaves that foot 26% of the load, on its pad's heel edge."""
    rewards = []
    for ramp, low, high in (
        ({}, 1.0, 1.0),
        ({"stance_cop_band_min_load_share": 0.45}, 0.85, 0.95),
        ({"stance_cop_band_full_price_load_share": 0.44, "stance_cop_band_min_load_share": 0.45}, 0.0, 0.0),
    ):
        env, base = _settled({**off_kwargs, **ON, **ramp})
        try:
            info = _pose(env, base, {"l_hip_roll": -0.042})
            share = info["r_cop_band_load_share"]
            assert 0.35 < share < 0.44 and 0.45 < info["l_cop_band_load_share"]
            guard = info["r_cop_band_guard"]
            assert low <= guard <= high and guard == pytest.approx(_guard(share, True, ramp), rel=1e-12, abs=1e-15)
            assert info["r_cop_band_counted"] == float(guard >= 1.0) and info["l_cop_band_guard"] == 1.0
            want, qualities = _expected(info, kwargs=ramp)
            assert [info["r_cop_band_quality"], info["l_cop_band_quality"]] == pytest.approx(qualities, rel=1e-12)
            assert info["reward_stance_cop_band"] == pytest.approx(want, rel=1e-12)
            rewards.append(info["reward_stance_cop_band"])
            if guard == 0.0:
                left = info["l_cop_band_quality"]
                assert info["reward_stance_cop_band"] == pytest.approx(-0.30 * (2.0 - left) / 2.0, rel=1e-12)
        finally:
            env.close()
    assert rewards[0] > rewards[1] > rewards[2]


def test_guard_2_a_foot_off_its_pad_pays_the_maximum(off_kwargs):
    """The right hip swung 0.35 rad back lifts the right pad: the limb is loaded, on its digits alone.  The pad is
    unloaded, so the foot's guard is 0 and it pays the full per-foot price, whatever its whole-foot CoP.  The left
    knee, straightened 0.02 rad, lightens the left foot to about 30% of the load: it sits on the load guard's ramp
    (0.25 -> 0.35) and pays part of its price; it stands inside both bands, so its quality is its guard factor.
    Through physics r12 the right toes flexed 0.4 rad did both; r13's shorter toes leave that pad on the floor."""
    env, base = _settled({**off_kwargs, **ON})
    try:
        info = _pose(env, base, {"r_hip_pitch": 0.35, "l_knee": -0.02})
        oracle = _oracle(env, Morphology.from_env(env, TYRANNOSAURUS_REX))
        assert oracle[0]["foot_loaded"] and not oracle[0]["pad_loaded"]
        assert info["r_cop_band_digit_share"] == pytest.approx(1.0)
        assert info["r_cop_band_guard"] == info["r_cop_band_counted"] == info["r_cop_band_pad_cop"] == 0.0
        share, left = info["l_cop_band_load_share"], info["l_cop_band_guard"]
        assert 0.25 < share < 0.35 and 0.0 < left < 1.0 and left == pytest.approx(_guard(share, True), rel=1e-12)
        assert info["l_cop_band_counted"] == 0.0 and info["l_cop_band_quality"] == left  # a guard below 1
        assert info["reward_stance_cop_band"] == pytest.approx(-0.30 * (2.0 - left) / 2.0, rel=1e-12)
    finally:
        env.close()


def test_guard_2_the_pad_band_prices_load_moved_onto_the_digits(off_kwargs):
    """Flex the right toes 0.2 rad to load both the pad and digits. On physics r13 the digits take 51% of the
    right load and hold the whole-foot CoP at +0.20, while the pad CoP moves back to -0.57. Both default bands
    are free at this pose. Tightening only the pad edge to -0.40 must charge the pad's excursion. R13's digits
    are hinged at the front of the pad, so the load they take leaves the pad towards its heel. Through
    r12 they were hinged near its rear, and the pose had the pad CoP at +0.59 against an upper edge of +0.50.
    """
    toes = {f"r_toe_d{d}_joint": 0.2 for d in (2, 3, 4)}
    env, base = _settled({**off_kwargs, **ON})
    try:
        info = _pose(env, base, toes)
        assert -0.65 < info["r_cop_band_pad_cop"] < -0.5 < 0.0 < info["r_cop_band_foot_cop"] < 0.4
        assert info["r_cop_band_digit_share"] > 0.3
        assert info["reward_stance_cop_band"] == 0.0
    finally:
        env.close()
    tight = {"stance_cop_band_pad_lower": -0.4}
    env, base = _settled({**off_kwargs, **ON, **tight})
    try:
        info = _pose(env, base, toes)
        pad = info["r_cop_band_pad_cop"]
        want = 0.30 * (1.0 - math.exp(-(((-0.4 - pad) / 0.357) ** 2))) / 2.0
        assert info["r_cop_band_quality"] < 1.0
        assert info["reward_stance_cop_band"] == pytest.approx(-want, rel=1e-12)
        assert info["reward_stance_cop_band"] == pytest.approx(_expected(info, kwargs=tight)[0], rel=1e-12)
    finally:
        env.close()


# ---------------------------------------------------------------------------------------------------- on: the mirror
#: The second case's ramp brackets the right foot's load share in this state: 0.429 on physics r13 (0.38 -> 0.47),
#: 0.384 on r10 (0.34 -> 0.43), 0.452 on r9 (0.40 -> 0.49).  R13 is read after 42 steps, not 40: at 40 its right foot
#: carries 0.270, which is on the default ramp too, and no case would have both feet fully counted.
@pytest.mark.parametrize(
    "ramp",
    [{}, {"stance_cop_band_full_price_load_share": 0.38, "stance_cop_band_min_load_share": 0.47}],
    ids=["defaults", "the right foot on the load ramp"],
)
def test_the_readings_swap_feet_under_the_mirror_and_the_term_does_not_move(off_kwargs, ramp):
    env = TyrannosaurusRexAnatomicalEnv(**off_kwargs, **ON, **ramp)
    try:
        mirror = SY.build_env_mirror(env, SY.BIPEDAL_HEADING_FREE_SCHEMA)
        env.reset(seed=3052)
        for action in np.random.default_rng(2).uniform(-0.2, 0.2, (42, 15)):
            env.step(action)
        mujoco.mj_forward(env.model, env.data)
        env._invalidate_substep_aggregates()
        env._step_count = env.stance_width_settle_steps + 1  # the gate open, so the paid reward is compared
        _, before = env._get_reward_info(np.zeros(15))
        SY.mirror_env_state(env, env, mirror)
        env._invalidate_substep_aggregates()
        _, after = env._get_reward_info(np.zeros(15))
        assert before["reward_stance_cop_band"] < 0.0
        if ramp:  # the right foot carries about 43% of the load here on physics r13: on the 0.38 -> 0.47 ramp
            assert 0.0 < before["r_cop_band_guard"] < 1.0 == before["l_cop_band_guard"]
        else:
            assert before["r_cop_band_guard"] == before["l_cop_band_guard"] == 1.0
        for name in PER_FOOT:
            assert after[f"r_cop_band_{name}"] == pytest.approx(before[f"l_cop_band_{name}"], abs=1e-9)
            assert after[f"l_cop_band_{name}"] == pytest.approx(before[f"r_cop_band_{name}"], abs=1e-9)
        for key in ("stance_cop_band_quality", "reward_stance_cop_band"):
            assert after[key] == pytest.approx(before[key], abs=1e-9)
    finally:
        env.close()


# ---------------------------------------------------------------------------------------------------- pure function
@pytest.mark.parametrize(
    ("foot_cop", "pad_cop", "guard"),
    [
        ((0.0, -0.1), (0.2, 0.1), (1.0, 1.0)),  # inside both bands
        ((-0.9, 0.1), (-0.95, 0.3), (1.0, 1.0)),  # a heel-side split foot (K2a-like)
        ((0.6, 0.0), (0.62, 0.2), (1.0, 1.0)),  # past the toe edge
        ((-0.5, 0.0), (-0.95, 0.2), (1.0, 1.0)),  # whole foot inside, pad on its heel: the pad band binds
        ((0.6, 0.0), (0.62, 0.2), (0.5, 1.0)),  # past the toe edge, halfway up the load ramp
        ((math.nan, 0.0), (math.nan, 0.2), (0.0, 1.0)),  # an unloaded foot: NaN readings, the maximum
        ((-0.3, 0.0), (0.0, 0.2), (0.0, 0.0)),  # neither counted: -w
    ],
)
def test_the_pure_function_is_the_design_formula(foot_cop, pad_cop, guard):
    reward, quality = reward_stance_cop_band(
        np.asarray(foot_cop), np.asarray(pad_cop), np.asarray(guard), (-0.6, 0.4), (-0.65, 0.65), 0.357, 0.30
    )
    want = [_quality(f, p, g) for f, p, g in zip(foot_cop, pad_cop, guard)]
    np.testing.assert_allclose(quality, want, rtol=1e-12, atol=1e-15)
    assert float(reward) == pytest.approx(-0.30 * (2.0 - sum(want)) / 2.0, rel=1e-12, abs=1e-15)
    assert -0.30 <= float(reward) <= 0.0 and np.isfinite(float(reward))
    swapped = reward_stance_cop_band(
        np.asarray(foot_cop[::-1]),
        np.asarray(pad_cop[::-1]),
        np.asarray(guard[::-1]),
        (-0.6, 0.4),
        (-0.65, 0.65),
        0.357,
        0.30,
    )
    assert _bytes(swapped[0]) == _bytes(reward)  # exactly invariant when the feet swap
    np.testing.assert_array_equal(swapped[1], np.asarray(quality)[::-1])


@pytest.mark.parametrize(("share", "guard"), [(0.20, 0.0), (0.25, 0.0), (0.30, 0.5), (0.35, 1.0), (0.40, 1.0)])
def test_the_load_guard_ramps_from_the_full_price_share_to_the_min_share(share, guard):
    """Guard 1 as the maintainer's decision 3a sets it: a loaded foot on its pad pays the full per-foot price at a
    share of 0.25 or less, none of the guard's price from 0.35 up, and a linear part between.  The other foot (1 -
    share) is fully guarded.  Both stand inside both bands, so each quality is its guard factor."""
    loaded = np.array([True, True])
    got = cop_band_load_guard(np.array([share, 1.0 - share]), loaded, loaded, 0.25, 0.35)
    np.testing.assert_allclose(got, [guard, 1.0], rtol=1e-12, atol=0.0)
    assert (got[0] == 0.0) == (share <= 0.25) and (got[0] == 1.0) == (share >= 0.35)  # exact at both ends
    reward, quality = reward_stance_cop_band(np.zeros(2), np.zeros(2), got, (-0.6, 0.4), (-0.65, 0.65), 0.357, 0.30)
    np.testing.assert_array_equal(quality, got)
    assert float(reward) == pytest.approx(-0.15 * (1.0 - guard), rel=1e-12, abs=1e-15)


@pytest.mark.parametrize(
    ("share", "foot_loaded", "pad_loaded"),
    [(0.6, False, True), (0.6, True, False), (math.nan, True, True), (math.inf, True, True)],
    ids=["unloaded", "off its pad", "a NaN share", "an infinite share"],
)
def test_the_load_guard_is_0_on_an_unloaded_foot_and_off_the_pad_whatever_its_share(share, foot_loaded, pad_loaded):
    """A foot that is unloaded or stands off its pad keeps the full per-foot price at any share, and so does a share
    that is not finite (no env reading gives one); its readings may be NaN (nothing read), and the term reads none of
    them."""
    got = cop_band_load_guard(
        np.array([share, 0.4]), np.array([foot_loaded, True]), np.array([pad_loaded, True]), 0.25, 0.35
    )
    np.testing.assert_array_equal(got, [0.0, 1.0])
    reward, quality = reward_stance_cop_band(
        np.array([math.nan, 0.0]), np.array([math.nan, 0.0]), got, (-0.6, 0.4), (-0.65, 0.65), 0.357, 0.30
    )
    np.testing.assert_array_equal(quality, [0.0, 1.0])
    assert float(reward) == pytest.approx(-0.15, abs=1e-15)


def test_the_load_guard_is_exact_at_both_ends_of_a_narrow_ramp():
    """The ramp's span is not floored (the env validates full_price < min), so even a 1e-10 ramp reads 0 at its foot
    and 1 at its top."""
    low, high = 0.3, 0.3 + 1e-10
    loaded = np.array([True, True])
    np.testing.assert_array_equal(cop_band_load_guard(np.array([low, high]), loaded, loaded, low, high), [0.0, 1.0])


def test_biped_score_matches_arrays_with_asymmetric_bands_and_a_narrow_ramp():
    low, high = 0.3, 0.3 + 1e-10
    band, pad_band = (-0.45, 0.3), (-0.25, 0.7)
    for right in (low, (low + high) / 2, high):
        reading = _reading((-0.51, 0.1), (0.0, 0.81), (right, 1 - right))
        penalty, shares, guards, quality = reward_biped_cop_band(
            reading, full_price_share=low, min_share=high, band=band, pad_band=pad_band, tolerance=0.18, weight=0.15
        )
        expected = cop_band_load_guard(reading.leg_force_mean, reading.foot_loaded, reading.pad_loaded, low, high)
        reward, scores = reward_stance_cop_band(reading.foot_cop, reading.pad_cop, expected, band, pad_band, 0.18, 0.15)
        np.testing.assert_array_equal(shares, reading.leg_force_mean)
        np.testing.assert_array_equal(guards, expected)
        np.testing.assert_array_equal(quality, scores)
        assert _bytes(penalty) == _bytes(reward)


def test_band_excess():
    values = np.array([-1.0, -0.6, 0.0, 0.4, 0.7])
    np.testing.assert_allclose(band_excess(values, -0.6, 0.4), [0.4, 0.0, 0.0, 0.0, 0.3], atol=1e-15)


def test_the_slopes_match_the_design_table():
    """The design table: one foot u past the band edge, per step per 0.1 span half-length, w 0.30 and tolerance 0.357:
    0.0360 / 0.0349 / 0.0331 / 0.0297 / 0.0268 at u = 0.26 / 0.30 / 0.33 / 0.37 / 0.40."""
    h = 1e-7
    for u, want in ((0.26, 0.0360), (0.30, 0.0349), (0.33, 0.0331), (0.37, 0.0297), (0.40, 0.0268)):

        def cost(x):
            reward, _ = reward_stance_cop_band(
                np.array([-0.6 - x, 0.0]), np.array([0.0, 0.0]), np.array([1.0, 1.0]), (-0.6, 0.4), (-0.65, 0.65),
                0.357, 0.30,
            )  # fmt: skip
            return -float(reward)

        slope = (cost(u + h) - cost(u - h)) / (2 * h) * 0.1
        assert slope == pytest.approx(want, abs=6e-5), u
