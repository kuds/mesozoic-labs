"""Tests for the per-foot pad telemetry (``environments/shared/gait/pad_telemetry.py``).

Synthetic traces first (pure numpy): a two-foot statue whose feet each stand
on a box pad and three digits, edited one defect at a time.  Then every
manifest model: which feet are pad feet, and on a short zero-action rollout
through the floor-truth recorder, that the per-foot gate statistic's max IS
the gate's ``max_sole_cop_fore_aft``, bit for bit, and that a model with no
box sole gets no pad field at all.  Last, the sole's two roll rails (the tilt
and the corner lift), whose per-foot maxima are the gate's, bit for bit, on
synthetic traces and on every model.
"""

from __future__ import annotations

import math
import os
from dataclasses import replace
from typing import Any

import numpy as np
import pytest

from environments.shared.gait.pad_telemetry import (
    DIGIT_FIELDS,
    FOOT_COP_EPISODE_FIELDS,
    FOOT_COP_STEP_FIELDS,
    PAD_EPISODE_FIELDS,
    PAD_STEP_FIELDS,
    RAIL_EPISODE_FIELDS,
    PadFoot,
    PadLayout,
    RailFoot,
    RailLayout,
    episode_pad_telemetry,
    episode_rail_telemetry,
    pad_step_columns,
)
from environments.shared.gait.recorder import EpisodeTrace
from environments.shared.gait.stance_metrics import episode_stance_metrics
from environments.shared.model_id import ModelId

STEPS = 400
SETTLE = 100
#: Per foot: the pad carries 80 N and each of three digits 5 N (a 15 % digit share, the T. rex statue's order).
PAD_N = 80.0
DIGIT_N = 5.0


def _trace(steps: int = STEPS) -> EpisodeTrace:
    """A two-foot statue: per foot a box pad (support geom 0 / 4) and three digits, the pad CoP centred."""
    feet = np.array([[0.0, -0.15, 0.0], [0.0, 0.15, 0.0]])
    support = np.tile([PAD_N, DIGIT_N, DIGIT_N, DIGIT_N], 2)
    leg = np.full((steps, 2), PAD_N + 3 * DIGIT_N)
    zeros = np.zeros((steps, 2))
    return EpisodeTrace(
        model_id=ModelId("synthetic_biped", "anatomical"),
        dt=0.01,
        frame_skip=5,
        body_weight_n=float(leg[0].sum()),
        labels=("r", "l"),
        support_geom_foot=(0, 0, 0, 0, 1, 1, 1, 1),
        support_geom_names=tuple(f"{s}_{part}" for s in "rl" for part in ("pad", "d2", "d3", "d4")),
        leg_floor_mean=leg.copy(),
        leg_floor_min=leg.copy(),
        leg_floor_max=leg.copy(),
        leg_down_frac=np.ones((steps, 2)),
        support_floor_mean=np.tile(support, (steps, 1)),
        support_loaded_frac=np.ones((steps, 8)),
        offsupport_floor_mean=zeros.copy(),
        nonleg_floor_mean=np.zeros(steps),
        nonleg_floor_max=np.zeros(steps),
        total_floor_mean=leg.sum(axis=1),
        total_floor_max=leg.sum(axis=1),
        feet_airborne_substeps=np.zeros(steps, dtype=np.int64),
        interleg_force_mean=zeros.copy(),
        interleg_substep_frac=np.zeros(steps),
        leg_body_force_mean=zeros.copy(),
        leg_body_substep_frac=np.zeros(steps),
        sole_contacts_mean=np.full((steps, 2), 4.0),
        sole_cop=np.zeros((steps, 2, 2)),
        # The whole foot: CoP at 0.14 m ahead of the ankle, the middle of the declared span [0.07, 0.21] m;
        # each digit loaded at a fifth of its length (the pad, support geoms 0 and 4, has no load position).
        foot_cop=np.full((steps, 2), 0.14),
        foot_support_span=np.tile([0.07, 0.21], (2, 1)),
        support_load_pos=np.tile([np.nan, 0.2, 0.2, 0.2], (steps, 2)),
        touch=leg.copy(),
        foot_pos=np.repeat(feet[None], steps, axis=0),
        root_pos=np.tile([0.0, 0.0, 0.5], (steps, 1)),
        root_quat=np.tile([1.0, 0.0, 0.0, 0.0], (steps, 1)),
        joint_qpos=np.zeros((steps, 3)),
        sole_tilt_deg=zeros.copy(),
        sole_roll_deg=zeros.copy(),
        sole_pitch_deg=zeros.copy(),
        sole_corner_lift=zeros.copy(),
        sole_min_height=zeros.copy(),
        action=np.zeros((steps, 4)),
        ctrl=np.zeros((steps, 4)),
        reward=np.ones(steps),
        spawn_foot_pos=feet.copy(),
        spawn_root_pos=np.array([0.0, 0.0, 0.5]),
        spawn_root_quat=np.array([1.0, 0.0, 0.0, 0.0]),
        spawn_sole_tilt_deg=np.zeros(2),
        home_sole_tilt_deg=np.zeros(2),
        truncated=True,
    )


LAYOUT = PadLayout(
    feet=(PadFoot(index=0, label="r", digit_support=(1, 2, 3)), PadFoot(index=1, label="l", digit_support=(5, 6, 7)))
)


def _with_cop(trace: EpisodeTrace, foot: int, values: Any) -> EpisodeTrace:
    cop = trace.sole_cop.copy()
    cop[:, foot, 0] = values
    return replace(trace, sole_cop=cop)


def _pads(trace: EpisodeTrace, layout: PadLayout = LAYOUT, settle: int = SETTLE) -> dict[str, float]:
    return episode_pad_telemetry(trace, layout, settle_steps=settle)


def _gate(trace: EpisodeTrace, settle: int = SETTLE) -> float:
    return episode_stance_metrics(trace, settle_steps=settle).max_sole_cop_fore_aft


# ── the signed CoP and the gate statistic, per foot ──────────────────────────


def test_the_statue_reads_a_centred_pad_and_its_digit_share_on_each_foot():
    result = _pads(_trace())
    assert set(result) == set(LAYOUT.episode_keys())
    assert LAYOUT.episode_keys() == tuple(f"{s}_{field}" for s in "rl" for field in PAD_EPISODE_FIELDS)
    for side in "rl":
        assert result[f"{side}_sole_cop_fore_aft"] == 0.0
        assert result[f"{side}_sole_cop_fore_aft_gate"] == 0.0
        assert result[f"{side}_digit_share"] == pytest.approx(3 * DIGIT_N / (PAD_N + 3 * DIGIT_N))


def test_the_sign_says_which_edge_and_which_foot():
    """Run A's posture: the right pad on its toe edge, the left one a little toward its heel."""
    trace = _with_cop(_with_cop(_trace(), 0, 1.0), 1, -0.2)
    result = _pads(trace)
    assert result["r_sole_cop_fore_aft"] == 1.0
    assert result["l_sole_cop_fore_aft"] == pytest.approx(-0.2)
    assert result["r_sole_cop_fore_aft_gate"] == 1.0
    assert result["l_sole_cop_fore_aft_gate"] == pytest.approx(0.2)
    # The gate keeps only the worse foot, unsigned.
    assert _gate(trace) == 1.0


def test_a_pad_rocking_heel_to_toe_reads_centred_signed_and_on_its_edges_in_the_gate_statistic():
    """Why both are kept: the signed mean of a rock is its centre, the gate's |CoP| its edges."""
    rock = np.where(np.arange(STEPS) % 2 == 0, 1.0, -1.0)
    result = _pads(_with_cop(_trace(), 0, rock))
    assert result["r_sole_cop_fore_aft"] == 0.0
    assert result["r_sole_cop_fore_aft_gate"] == 1.0


def test_only_the_window_counts():
    settle_edge = np.where(np.arange(STEPS) < SETTLE, 1.0, 0.25)
    result = _pads(_with_cop(_trace(), 1, settle_edge))
    assert result["l_sole_cop_fore_aft"] == pytest.approx(0.25)
    assert result["l_sole_cop_fore_aft_gate"] == pytest.approx(0.25)


def test_an_unloaded_step_is_left_out_of_the_signed_mean_and_counts_one_in_the_gate_statistic():
    """The gate's two unloaded cases: no sole floor force (NaN CoP), and a sole only grazing the floor."""
    trace = _with_cop(_trace(), 0, 0.4)
    cop = trace.sole_cop.copy()
    cop[SETTLE : SETTLE + 75, 0, 0] = np.nan  # a quarter of the window lifted
    contacts = trace.sole_contacts_mean.copy()
    contacts[SETTLE + 75 : SETTLE + 150, 0] = 0.0  # a quarter grazing (CoP finite, no loaded contact)
    trace = replace(trace, sole_cop=cop, sole_contacts_mean=contacts)
    result = _pads(trace)
    assert result["r_sole_cop_fore_aft"] == pytest.approx(0.4)
    assert result["r_sole_cop_fore_aft_gate"] == pytest.approx(0.5 * 1.0 + 0.5 * 0.4)
    assert result["r_sole_cop_fore_aft_gate"] == _gate(trace)


def test_a_pad_never_loaded_has_no_signed_cop_and_reads_one_in_the_gate_statistic():
    result = _pads(_with_cop(_trace(), 1, np.nan))
    assert math.isnan(result["l_sole_cop_fore_aft"])
    assert result["l_sole_cop_fore_aft_gate"] == 1.0


@pytest.mark.parametrize("seed", range(5))
def test_the_max_of_the_per_foot_gate_statistic_is_the_gates_value_bit_for_bit(seed):
    rng = np.random.default_rng(seed)
    trace = _trace()
    cop = rng.uniform(-1.0, 1.0, size=(STEPS, 2, 2))
    cop[rng.random((STEPS, 2)) < 0.1] = np.nan
    contacts = rng.choice([0.0, 0.4, 2.0, 4.0], size=(STEPS, 2), p=[0.1, 0.1, 0.4, 0.4])
    trace = replace(trace, sole_cop=cop, sole_contacts_mean=contacts)
    result = _pads(trace)
    per_foot = [result["r_sole_cop_fore_aft_gate"], result["l_sole_cop_fore_aft_gate"]]
    assert max(per_foot) == _gate(trace)


def test_a_foot_whose_sole_is_not_a_box_has_no_cop_field_value():
    """The gate reads box soles only (a finite corner lift on every window step); neither does the telemetry."""
    trace = _with_cop(_trace(), 1, 0.9)
    lift = trace.sole_corner_lift.copy()
    lift[:, 1] = np.nan
    result = _pads(replace(trace, sole_corner_lift=lift))
    assert math.isnan(result["l_sole_cop_fore_aft"]) and math.isnan(result["l_sole_cop_fore_aft_gate"])
    assert result["r_sole_cop_fore_aft_gate"] == 0.0
    # The digit share does not depend on the sole's shape.
    assert result["l_digit_share"] == pytest.approx(0.15 / 0.95)


# ── the digit share ──────────────────────────────────────────────────────────


def test_the_digit_share_is_the_digits_window_force_over_the_whole_limbs():
    trace = _trace()
    support = trace.support_floor_mean.copy()
    leg = trace.leg_floor_mean.copy()
    support[SETTLE:, 1:4] = 0.0  # the right digits lift in the window...
    leg[SETTLE:, 0] = PAD_N + 10.0  # ...and a shin carries 10 N off the support set
    result = _pads(replace(trace, support_floor_mean=support, leg_floor_mean=leg))
    assert result["r_digit_share"] == 0.0
    assert result["l_digit_share"] == pytest.approx(15.0 / 95.0)
    # The settle window does not count.
    support = trace.support_floor_mean.copy()
    support[:SETTLE, 5:8] = 0.0
    assert _pads(replace(trace, support_floor_mean=support))["l_digit_share"] == pytest.approx(15.0 / 95.0)


def test_a_foot_with_no_digit_has_no_digit_share_field_and_a_window_with_no_load_reads_nan():
    """No digit declared (for example, the compsognathus robot's sole): the field does not exist, rather
    than a 0 that would read as "the digits carry nothing".  NaN is kept for a field that exists but was not
    measured."""
    no_digits = PadLayout(feet=(PadFoot(0, "r", ()), PadFoot(1, "l", (5, 6, 7))))
    assert no_digits.episode_keys() == (
        "r_sole_cop_fore_aft",
        "r_sole_cop_fore_aft_gate",
        "l_sole_cop_fore_aft",
        "l_sole_cop_fore_aft_gate",
        "l_digit_share",
    )
    assert no_digits.step_keys() == ("r_sole_cop_fore_aft", "l_sole_cop_fore_aft", "l_digit_share")
    result = _pads(_trace(), no_digits)
    assert "r_digit_share" not in result and result["r_sole_cop_fore_aft_gate"] == 0.0
    assert tuple(pad_step_columns(_trace(), no_digits)) == no_digits.step_keys()
    leg = _trace().leg_floor_mean.copy()
    leg[:, 1] = 0.0
    assert math.isnan(_pads(replace(_trace(), leg_floor_mean=leg))["l_digit_share"])


# ── the whole foot and its digits (a foot that declares a support span) ──────

DIGITS = ("toe_d2", "toe_d3", "toe_d4")
#: The T. rex's layout: hinged digits, and the span [0.07, 0.21] m ahead of the ankle (``_trace``'s).
WHOLE = PadLayout(
    feet=(
        PadFoot(0, "r", (1, 2, 3), digit_names=DIGITS, digit_hinged=(True,) * 3, whole_foot=True),
        PadFoot(1, "l", (5, 6, 7), digit_names=DIGITS, digit_hinged=(True,) * 3, whole_foot=True),
    )
)


def _with_foot_cop(trace: EpisodeTrace, foot: int, values: Any) -> EpisodeTrace:
    cop = trace.foot_cop.copy()
    cop[:, foot] = values
    return replace(trace, foot_cop=cop)


def test_a_foot_with_a_span_and_hinged_digits_has_every_field_foot_major():
    keys = WHOLE.episode_keys()
    expected = []
    for side in "rl":
        expected += [f"{side}_{field}" for field in PAD_EPISODE_FIELDS + FOOT_COP_EPISODE_FIELDS]
        expected += [f"{side}_{digit}_{field}" for digit in DIGITS for field in DIGIT_FIELDS]
    assert keys == tuple(expected) and len(set(keys)) == len(keys)
    steps = []
    for side in "rl":
        steps += [f"{side}_{field}" for field in PAD_STEP_FIELDS + FOOT_COP_STEP_FIELDS]
        steps += [f"{side}_{digit}_{field}" for digit in DIGITS for field in DIGIT_FIELDS]
    assert WHOLE.step_keys() == tuple(steps)
    result = _pads(_trace(), WHOLE)
    assert set(result) == set(keys)
    for side in "rl":
        assert result[f"{side}_foot_cop_fore_aft"] == 0.0 and result[f"{side}_foot_cop_fore_aft_gate"] == 0.0
        assert result[f"{side}_foot_cop_std_m"] == pytest.approx(0.0, abs=1e-15)
        assert math.isnan(result[f"{side}_foot_cop_dominant_hz"])  # a still series has no frequency
        # 95 N on the limb, its CoP 0.07 m behind the toe line and 0.07 m ahead of the heel line.
        assert result[f"{side}_toe_margin_nm"] == pytest.approx(95.0 * 0.07)
        assert result[f"{side}_heel_margin_nm"] == pytest.approx(95.0 * 0.07)
        for digit in DIGITS:
            assert result[f"{side}_{digit}_load_share"] == pytest.approx(DIGIT_N / (PAD_N + 3 * DIGIT_N))
            assert result[f"{side}_{digit}_load_pos"] == pytest.approx(0.2)
    # The pad's fields read as before, the digits' total share included.
    assert result["r_digit_share"] == pytest.approx(3 * DIGIT_N / (PAD_N + 3 * DIGIT_N))


@pytest.mark.parametrize("seed", range(4))
def test_the_max_of_the_per_foot_whole_foot_statistic_is_the_metric_bit_for_bit(seed):
    rng = np.random.default_rng(seed)
    trace = _trace()
    cop = 0.14 + rng.normal(0.0, 0.05, size=trace.foot_cop.shape)
    cop[rng.random(cop.shape) < 0.1] = np.nan  # unloaded steps
    leg_max = trace.leg_floor_max.copy()
    leg_max[rng.random(leg_max.shape) < 0.05] = 0.05  # a limb that only grazes the floor
    trace = replace(trace, foot_cop=cop, leg_floor_max=leg_max)
    result = _pads(trace, WHOLE)
    metric = episode_stance_metrics(trace, settle_steps=SETTLE).max_foot_cop_fore_aft
    assert max(result["r_foot_cop_fore_aft_gate"], result["l_foot_cop_fore_aft_gate"]) == metric


def test_a_foot_rocking_heel_to_toe_shows_in_its_spread_and_frequency_not_its_signed_mean():
    """The window mean is blind to a foot rocking heel to toe: the std and the frequency are not."""
    t = np.arange(STEPS)
    rock = 0.14 + 0.02 * np.sin(2 * np.pi * 5.0 * t * 0.01)  # 5 Hz, 20 mm amplitude, at dt 0.01
    result = _pads(_with_foot_cop(_trace(), 0, rock), WHOLE)
    assert abs(result["r_foot_cop_fore_aft"]) < 1e-12
    assert result["r_foot_cop_std_m"] == pytest.approx(0.02 / math.sqrt(2), rel=1e-6)
    assert result["r_foot_cop_dominant_hz"] == pytest.approx(5.0)
    assert result["r_foot_cop_fore_aft_gate"] == pytest.approx(np.mean(np.abs(rock[SETTLE:] - 0.14)) / 0.07)


def test_the_margins_are_the_floor_moment_left_to_each_line_and_go_negative_past_it():
    trace = _with_foot_cop(_trace(), 0, 0.245)  # 35 mm past the toe line, on the digits
    result = _pads(trace, WHOLE)
    assert result["r_foot_cop_fore_aft"] == pytest.approx(1.5)
    assert result["r_toe_margin_nm"] == pytest.approx(95.0 * (0.21 - 0.245))
    assert result["r_heel_margin_nm"] == pytest.approx(95.0 * (0.245 - 0.07))
    assert result["l_toe_margin_nm"] == pytest.approx(95.0 * 0.07)  # the other foot is untouched


def test_an_unloaded_step_is_left_out_of_the_whole_foot_readings_and_counts_one_in_its_statistic():
    trace = _trace()
    cop = trace.foot_cop.copy()
    cop[:, 1] = 0.161  # 0.3 span half-lengths ahead of the middle
    cop[SETTLE : SETTLE + 150, 1] = np.nan  # half the window: no limb floor force
    leg_max = trace.leg_floor_max.copy()
    leg_max[SETTLE + 150 : SETTLE + 225, 1] = 0.05  # a quarter: grazing, a CoP but no load
    result = _pads(replace(trace, foot_cop=cop, leg_floor_max=leg_max), WHOLE)
    assert result["l_foot_cop_fore_aft"] == pytest.approx(0.3)
    assert result["l_foot_cop_fore_aft_gate"] == pytest.approx(0.75 * 1.0 + 0.25 * 0.3)
    assert result["l_foot_cop_std_m"] == pytest.approx(0.0, abs=1e-15)
    assert result["l_toe_margin_nm"] == pytest.approx(95.0 * (0.21 - 0.161))
    never = _pads(_with_foot_cop(_trace(), 1, np.nan), WHOLE)
    assert never["l_foot_cop_fore_aft_gate"] == 1.0
    for field in ("foot_cop_fore_aft", "foot_cop_std_m", "foot_cop_dominant_hz", "toe_margin_nm", "heel_margin_nm"):
        assert math.isnan(never[f"l_{field}"]), field


def test_a_digits_load_position_is_force_weighted_and_exists_only_on_a_hinged_digit():
    trace = _trace()
    support = trace.support_floor_mean.copy()
    position = trace.support_load_pos.copy()
    support[SETTLE:, 1] = np.where(np.arange(STEPS - SETTLE) % 2 == 0, 9.0, 1.0)
    position[SETTLE:, 1] = np.where(np.arange(STEPS - SETTLE) % 2 == 0, 0.1, 0.9)
    position[SETTLE:, 2] = np.nan  # digit III never loaded in the window
    support[SETTLE:, 2] = 0.0
    result = _pads(replace(trace, support_floor_mean=support, support_load_pos=position), WHOLE)
    assert result["r_toe_d2_load_pos"] == pytest.approx((9 * 0.1 + 1 * 0.9) / 10)  # not the plain mean 0.5
    assert math.isnan(result["r_toe_d3_load_pos"]) and result["r_toe_d3_load_share"] == 0.0
    # The anatomical compsognathus: digits on the pad's own body, no MTP joint, so no load position.
    fixed = PadLayout(feet=(PadFoot(0, "r", (1, 2, 3), digit_names=DIGITS, digit_hinged=(False,) * 3),))
    assert fixed.episode_keys() == (
        "r_sole_cop_fore_aft",
        "r_sole_cop_fore_aft_gate",
        "r_digit_share",
        "r_toe_d2_load_share",
        "r_toe_d3_load_share",
        "r_toe_d4_load_share",
    )
    assert "r_toe_d2_load_pos" not in _pads(_trace(), fixed)


def test_the_whole_foot_step_columns_reproduce_the_episode_values():
    trace = _with_foot_cop(_trace(), 0, np.linspace(0.05, 0.25, STEPS))
    cop = trace.foot_cop.copy()
    cop[SETTLE + 10 : SETTLE + 40, 0] = np.nan
    trace = replace(trace, foot_cop=cop)
    columns = pad_step_columns(trace, WHOLE)
    assert tuple(columns) == WHOLE.step_keys()
    result = _pads(trace, WHOLE)
    signed = columns["r_foot_cop_fore_aft"][SETTLE:]
    assert np.nanmean(signed) == pytest.approx(result["r_foot_cop_fore_aft"])
    gate = np.mean(np.where(np.isnan(signed), 1.0, np.abs(signed)))
    assert gate == pytest.approx(result["r_foot_cop_fore_aft_gate"])
    for field in ("toe_margin_nm", "heel_margin_nm"):
        assert np.nanmean(columns[f"r_{field}"][SETTLE:]) == pytest.approx(result[f"r_{field}"])
    assert columns["r_toe_d3_load_share"] == pytest.approx(np.full(STEPS, DIGIT_N / 95.0))
    assert columns["r_toe_d3_load_pos"] == pytest.approx(np.full(STEPS, 0.2))


# ── windows, layouts and arguments ───────────────────────────────────────────


def test_an_episode_that_ends_inside_the_settle_window_is_unmeasured():
    result = _pads(_trace(steps=80))
    assert set(result) == set(LAYOUT.episode_keys())
    assert all(math.isnan(value) for value in result.values())


def test_an_empty_layout_has_no_field():
    assert PadLayout().episode_keys() == () and PadLayout().step_keys() == ()
    assert _pads(_trace(), PadLayout()) == {}
    assert pad_step_columns(_trace(), PadLayout()) == {}


@pytest.mark.parametrize("settle_steps", [-1, 1.5, True])
def test_settle_steps_must_be_a_whole_non_negative_count(settle_steps):
    with pytest.raises(ValueError, match="settle_steps"):
        episode_pad_telemetry(_trace(), LAYOUT, settle_steps=settle_steps)


def test_the_step_columns_reproduce_the_episode_values():
    """The replay CSV's columns: the gate statistic over any window is the mean of |value| with a gap read as 1."""
    trace = _with_cop(_trace(), 0, np.linspace(-0.5, 1.0, STEPS))
    cop = trace.sole_cop.copy()
    cop[SETTLE + 10 : SETTLE + 40, 0, 0] = np.nan
    trace = replace(trace, sole_cop=cop)
    columns = pad_step_columns(trace, LAYOUT)
    assert tuple(columns) == LAYOUT.step_keys() == tuple(f"{s}_{field}" for s in "rl" for field in PAD_STEP_FIELDS)
    assert all(column.shape == (STEPS,) for column in columns.values())
    signed = columns["r_sole_cop_fore_aft"][SETTLE:]
    result = _pads(trace)
    assert np.nanmean(signed) == pytest.approx(result["r_sole_cop_fore_aft"])
    assert np.mean(np.where(np.isnan(signed), 1.0, np.abs(signed))) == pytest.approx(result["r_sole_cop_fore_aft_gate"])
    assert np.isnan(columns["r_sole_cop_fore_aft"][SETTLE + 10 : SETTLE + 40]).all()
    assert columns["l_digit_share"] == pytest.approx(np.full(STEPS, 15.0 / 95.0))
    leg = trace.leg_floor_mean.copy()
    leg[5, 1] = 0.0
    assert np.isnan(pad_step_columns(replace(trace, leg_floor_mean=leg), LAYOUT)["l_digit_share"][5])


# ── every manifest model ─────────────────────────────────────────────────────

#: Per model: whether its pad feet declare a support span (the whole-foot fields), and how many of each foot's
#: digits are hinged (the load position).  Only the T. rex has either.
WHOLE_FOOT = {
    ModelId("allosaurus_fragilis", "anatomical"): (False, 0),
    ModelId("tyrannosaurus_rex", "anatomical"): (True, 3),
    ModelId("compsognathus_longipes", "anatomical"): (False, 0),
    ModelId("compsognathus_longipes", "robot"): (False, 0),
    ModelId("dibothrosuchus_elaphros", "anatomical"): (False, 0),
    ModelId("velociraptor_mongoliensis", "anatomical"): (False, 0),
    ModelId("brachiosaurus_altithorax", "anatomical"): (False, 0),
    ModelId("triceratops_horridus", "anatomical"): (False, 0),
    ModelId("triceratops_horridus", "robot"): (False, 0),
}
#: Each model's pad feet and digit count per foot (the box soles of FOOT_SUPPORT; digits = its support less its sole).
PAD_FEET = {
    ModelId("allosaurus_fragilis", "anatomical"): {},  # ellipsoid MTP pads and capsule digit pads
    ModelId("tyrannosaurus_rex", "anatomical"): {"r": 3, "l": 3},
    ModelId("compsognathus_longipes", "anatomical"): {"r": 3, "l": 3},
    ModelId("compsognathus_longipes", "robot"): {"r": 0, "l": 0},
    ModelId("dibothrosuchus_elaphros", "anatomical"): {"fr": 4, "fl": 4, "rr": 4, "rl": 4},
    ModelId("velociraptor_mongoliensis", "anatomical"): {},
    ModelId("brachiosaurus_altithorax", "anatomical"): {},
    ModelId("triceratops_horridus", "anatomical"): {},
    ModelId("triceratops_horridus", "robot"): {},  # capsule soles, no box pad (FOOT_SUPPORT's sole is None)
}


def test_the_table_covers_every_manifest_model():
    from environments.shared.species_names import model_ids

    assert set(PAD_FEET) == set(model_ids()) == set(WHOLE_FOOT)


def _rollout(model_id: ModelId, steps: int) -> tuple[EpisodeTrace, Any]:
    """One zero-action episode of *model_id*'s hold env through the floor-truth recorder, cut at *steps*."""
    pytest.importorskip("mujoco")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    from environments.shared.config import load_stage_config
    from environments.shared.gait.morphology import Morphology
    from environments.shared.gait.recorder import SubstepContactRecorder
    from environments.shared.species_registry import env_class

    env = env_class(model_id)(**load_stage_config(model_id, "hold")["env_kwargs"])
    try:
        morphology = Morphology.from_env(env, model_id)
        with SubstepContactRecorder(env, morphology) as recorder:
            env.reset(seed=3042)
            action = np.zeros(env.action_space.shape)
            for _ in range(steps):
                _obs, reward, terminated, truncated, _info = env.step(action)
                recorder.end_step(action, float(reward))
                if terminated or truncated:
                    break
            trace = recorder.end_episode(terminated=bool(terminated), truncated=bool(truncated))
    finally:
        env.close()
    return trace, morphology


@pytest.mark.parametrize("model_id", sorted(PAD_FEET), ids=str)
def test_every_model_reads_its_pads_as_the_gate_does(model_id):
    """The layout follows FOOT_SUPPORT, and the per-foot gate statistic's max is the gate's own value."""
    trace, morphology = _rollout(model_id, steps=160)
    layout = PadLayout.from_morphology(morphology)
    assert {foot.label: len(foot.digit_support) for foot in layout.feet} == PAD_FEET[model_id]
    for foot in layout.feet:
        names = [trace.support_geom_names[index] for index in foot.digit_support]
        assert all(name.startswith((f"{foot.label}_toe", f"{foot.label}_digit")) for name in names), names
    settle = 100
    result = episode_pad_telemetry(trace, layout, settle_steps=settle)
    gate = episode_stance_metrics(trace, settle_steps=settle).max_sole_cop_fore_aft
    whole_metric = episode_stance_metrics(trace, settle_steps=settle).max_foot_cop_fore_aft
    spanned, hinged = WHOLE_FOOT[model_id]
    assert len(set(layout.episode_keys())) == len(layout.episode_keys())
    if not spanned:
        # A field exists only on a foot that has what it measures: no span, no whole-foot field or metric.
        assert not any("foot_cop" in key or "margin" in key for key in layout.episode_keys())
        assert math.isnan(whole_metric) and np.isnan(trace.foot_cop).all()
    if not layout.feet:
        assert result == {} and pad_step_columns(trace, layout) == {}
        assert math.isnan(gate)  # no box sole: the gate's fore-aft CoP is unmeasured too
        return
    assert all(foot.whole_foot == spanned for foot in layout.feet)
    assert all(sum(foot.digit_hinged) == hinged for foot in layout.feet)
    if spanned:
        whole = [result[f"{foot.label}_foot_cop_fore_aft_gate"] for foot in layout.feet]
        assert max(whole) == whole_metric
    per_foot = [result[f"{foot.label}_sole_cop_fore_aft_gate"] for foot in layout.feet]
    assert max(per_foot) == gate
    for foot in layout.feet:
        signed = result[f"{foot.label}_sole_cop_fore_aft"]
        assert -1.0 <= signed <= 1.0
        assert abs(signed) <= result[f"{foot.label}_sole_cop_fore_aft_gate"] + 1e-12
        if foot.digit_support:
            assert 0.0 < result[f"{foot.label}_digit_share"] < 1.0
            shares = [result[f"{foot.label}_{name}_load_share"] for name in foot.digit_names]
            assert sum(shares) == pytest.approx(result[f"{foot.label}_digit_share"], rel=1e-12)
            for name, is_hinged in zip(foot.digit_names, foot.digit_hinged):
                assert (f"{foot.label}_{name}_load_pos" in result) == is_hinged
                if is_hinged:
                    assert -0.2 <= result[f"{foot.label}_{name}_load_pos"] <= 1.0
        else:
            assert f"{foot.label}_digit_share" not in result
            assert not any(key.startswith(f"{foot.label}_") and "load_" in key for key in result)


# ── the sole's roll rails ────────────────────────────────────────────────────

RAILS = RailLayout(feet=(RailFoot(index=0, label="r"), RailFoot(index=1, label="l")))


def _rails(trace: EpisodeTrace, layout: RailLayout = RAILS, settle: int = SETTLE) -> dict[str, float]:
    return episode_rail_telemetry(trace, layout, settle_steps=settle)


def _with_sole(trace: EpisodeTrace, foot: int, *, tilt: Any = None, lift: Any = None) -> EpisodeTrace:
    tilts, lifts = trace.sole_tilt_deg.copy(), trace.sole_corner_lift.copy()
    if tilt is not None:
        tilts[:, foot] = tilt
    if lift is not None:
        lifts[:, foot] = lift
    return replace(trace, sole_tilt_deg=tilts, sole_corner_lift=lifts)


def test_the_rail_keys_are_foot_major():
    assert RAILS.episode_keys() == (
        "r_sole_tilt_deg",
        "r_sole_corner_lift_m",
        "l_sole_tilt_deg",
        "l_sole_corner_lift_m",
    )
    assert [metric for _field, metric in RAIL_EPISODE_FIELDS] == ["max_sole_tilt_deg", "max_sole_corner_lift_m"]
    assert RailLayout().episode_keys() == ()


def test_each_foots_window_mean_tilt_and_corner_lift_and_only_the_window_counts():
    settled = np.where(np.arange(STEPS) < SETTLE, 9.0, 1.5)
    trace = _with_sole(_trace(), 0, tilt=settled, lift=np.where(np.arange(STEPS) < SETTLE, 0.02, 0.003))
    trace = _with_sole(trace, 1, tilt=0.4, lift=0.001)
    result = _rails(trace)
    assert result == pytest.approx(
        {"r_sole_tilt_deg": 1.5, "r_sole_corner_lift_m": 0.003, "l_sole_tilt_deg": 0.4, "l_sole_corner_lift_m": 0.001}
    )
    metrics = episode_stance_metrics(trace, settle_steps=SETTLE)
    assert max(result["r_sole_tilt_deg"], result["l_sole_tilt_deg"]) == metrics.max_sole_tilt_deg
    assert max(result["r_sole_corner_lift_m"], result["l_sole_corner_lift_m"]) == metrics.max_sole_corner_lift_m


@pytest.mark.parametrize("seed", range(5))
def test_the_max_of_the_per_foot_rails_is_the_gates_value_bit_for_bit(seed):
    rng = np.random.default_rng(seed)
    lift = rng.uniform(0.0, 0.01, size=(STEPS, 2))
    lift[rng.random((STEPS, 2)) < 0.05] = np.nan  # the finite-step mean the gate takes
    trace = replace(_trace(), sole_tilt_deg=rng.uniform(0.0, 4.0, size=(STEPS, 2)), sole_corner_lift=lift)
    result = _rails(trace)
    metrics = episode_stance_metrics(trace, settle_steps=SETTLE)
    assert max(result["r_sole_tilt_deg"], result["l_sole_tilt_deg"]) == metrics.max_sole_tilt_deg
    assert max(result["r_sole_corner_lift_m"], result["l_sole_corner_lift_m"]) == metrics.max_sole_corner_lift_m


def test_an_unmeasured_corner_lift_reads_nan_and_the_gate_skips_it():
    trace = _with_sole(_with_sole(_trace(), 1, lift=np.nan), 0, lift=0.002)
    result = _rails(trace)
    assert math.isnan(result["l_sole_corner_lift_m"]) and result["r_sole_corner_lift_m"] == pytest.approx(0.002)
    assert episode_stance_metrics(trace, settle_steps=SETTLE).max_sole_corner_lift_m == result["r_sole_corner_lift_m"]


def test_an_empty_window_or_layout_reads_nan_or_nothing():
    assert all(math.isnan(value) for value in _rails(_trace(), settle=STEPS).values())
    assert _rails(_trace(), RailLayout()) == {}
    with pytest.raises(ValueError, match="settle_steps"):
        _rails(_trace(), settle=-1)


def test_the_rail_feet_are_the_pad_feet():
    """The roll rails follow the pad fields' rule, so they add no foot, and no recorder, to any model."""
    assert set(RAIL_FEET) == set(PAD_FEET)
    assert all(RAIL_FEET[model_id] == tuple(PAD_FEET[model_id]) for model_id in PAD_FEET)


#: Each model's box-soled feet, the roll rails' feet (``FOOT_SUPPORT``).
RAIL_FEET = {
    ModelId("allosaurus_fragilis", "anatomical"): (),
    ModelId("tyrannosaurus_rex", "anatomical"): ("r", "l"),
    ModelId("compsognathus_longipes", "anatomical"): ("r", "l"),
    ModelId("compsognathus_longipes", "robot"): ("r", "l"),
    ModelId("dibothrosuchus_elaphros", "anatomical"): ("fr", "fl", "rr", "rl"),
    ModelId("velociraptor_mongoliensis", "anatomical"): (),
    ModelId("brachiosaurus_altithorax", "anatomical"): (),
    ModelId("triceratops_horridus", "anatomical"): (),
    ModelId("triceratops_horridus", "robot"): (),
}


@pytest.mark.parametrize("model_id", sorted(RAIL_FEET), ids=str)
def test_every_model_reads_its_roll_rails_as_the_gate_does(model_id):
    """The layout is the box soles, and each per-foot rail's max is the gate's own value, bit for bit."""
    trace, morphology = _rollout(model_id, steps=160)
    layout = RailLayout.from_morphology(morphology)
    assert tuple(foot.label for foot in layout.feet) == RAIL_FEET[model_id]
    result = episode_rail_telemetry(trace, layout, settle_steps=100)
    metrics = episode_stance_metrics(trace, settle_steps=100)
    assert tuple(result) == layout.episode_keys()
    if not layout.feet:
        assert result == {}
        # Brachiosaurus and Allosaurus ellipsoid pads have a measurable tilt and no box corners.  (The Allosaurus's
        # statue stands past the settle window since physics r3; on its torque plant it fell at step 91, before it.)
        assert math.isfinite(metrics.max_sole_tilt_deg) == (
            model_id.species in ("brachiosaurus_altithorax", "allosaurus_fragilis")
        )
        assert math.isnan(metrics.max_sole_corner_lift_m)
        return
    assert all(math.isfinite(value) for value in result.values())
    tilts = [result[f"{foot.label}_sole_tilt_deg"] for foot in layout.feet]
    lifts = [result[f"{foot.label}_sole_corner_lift_m"] for foot in layout.feet]
    assert max(tilts) == metrics.max_sole_tilt_deg
    assert max(lifts) == metrics.max_sole_corner_lift_m
    # The report's per-foot means, reduced the same way but not by the same array expression.
    assert tilts == pytest.approx([metrics.mean_sole_tilt_deg[foot.index] for foot in layout.feet], rel=1e-12)
    assert lifts == pytest.approx([metrics.mean_sole_corner_lift_m[foot.index] for foot in layout.feet], rel=1e-12)
