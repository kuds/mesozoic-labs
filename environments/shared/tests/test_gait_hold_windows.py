"""Regressions for report-only Hold measurements on known floor forces."""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest

from environments.shared.gait.hold_windows import (
    TEXT_FIELDS,
    episode_hold_windows,
    hold_window_fields,
)
from environments.shared.gait.stance_metrics import episode_stance_metrics

from .test_gait_stance_metrics import statue_trace


@pytest.mark.parametrize("dt", [0.01, 0.02])
def test_alternating_command_amplitude_uses_the_peak_full_second_after_settling(dt):
    width = round(1 / dt)
    settle = width + 1
    trace = statue_trace(settle + 2 * width, dt=dt)
    actions = trace.action
    actions[:settle:2] = 1
    actions[settle:] = np.arange(2 * width)[:, None] * 0.001 - 0.1
    assert episode_hold_windows(trace, settle_steps=settle)["action_alternating_rms"] == pytest.approx(0)

    # Phase changes between channels must not cancel. The final second
    # contains exactly one complete window with both alternating channels.
    amplitude = np.zeros(actions.shape[1])
    amplitude[:2] = (0.3, -0.4)
    actions[-width::2] += amplitude
    actions[-width + 1 :: 2] -= amplitude
    diag = episode_hold_windows(trace, settle_steps=settle)
    assert diag["action_alternating_rms"] == pytest.approx(0.5 / math.sqrt(actions.shape[1]))

    actions[-1, 0] = np.nan
    diag = episode_hold_windows(trace, settle_steps=settle)
    assert math.isnan(diag["action_alternating_rms"])
    assert diag["lightest_window_all_feet_support"] == 1


@pytest.mark.parametrize("dt", [0.01, 0.02])
def test_include_the_last_second_without_scoring_settling_or_averaging_step_ratios(dt):
    width = round(1 / dt)
    settle = width
    trace = statue_trace(settle + width + width // 2, n_feet=4, dt=dt)
    trace.leg_floor_mean[:settle] = 0
    trace.leg_floor_mean[settle:] = [25, 25, 25, 25]
    trace.leg_floor_mean[-width:] = [10, 45, 40, 5]
    trace.leg_floor_mean[-width::2] = [10, 10, 10, 10]
    trace.leg_down_frac[-1, 3] = 0

    diag = episode_hold_windows(trace, settle_steps=settle)
    assert diag["lightest_foot_start_s"] == 0.5
    assert diag["lightest_foot_sliding"] == "rl"
    assert diag["lightest_window_mean_force_n"] == 70
    assert diag["lightest_window_all_feet_support"] == pytest.approx(1 - dt)
    assert diag["foot_load_share_sliding_min"] == pytest.approx(15 / 140)
    for label, force in zip(trace.labels, [20, 55, 50, 15], strict=True):
        assert diag[f"{label}_lightest_window_share"] == pytest.approx(force / 140)
    assert diag["fr_load_share_sliding_min"] == pytest.approx(20 / 140)
    # The gate still uses its original, non-overlapping blocks.
    assert episode_stance_metrics(trace, settle_steps=settle).min_foot_load_share_windowed > 0.15


def test_a_diagonal_load_shift_cancels_across_sides_but_not_within_pairs():
    trace = replace(statue_trace(100, n_feet=4), labels=("rl", "fr", "fl", "rr"))
    trace.leg_floor_mean[:] = [5, 10, 45, 40]
    diag = episode_hold_windows(trace, settle_steps=0)
    assert diag["lightest_foot_sliding"] == "rl"
    assert diag["front_load_imbalance_sliding_max"] == pytest.approx(35 / 55)
    assert diag["rear_load_imbalance_sliding_max"] == pytest.approx(35 / 45)
    assert diag["fr_lightest_window_share"] + diag["rr_lightest_window_share"] == pytest.approx(0.5)


def test_box_pressure_has_its_own_timing_and_separates_loaded_edge_from_no_contact():
    trace = statue_trace(250, n_feet=4)
    trace.sole_cop[:50, 0, 0] = 1
    trace.sole_cop[150:, 2, 0] = -0.9
    trace.sole_contacts_mean[150::2, 2] = 0
    diag = episode_hold_windows(trace, settle_steps=50)
    assert diag["lightest_foot_start_s"] == 0
    assert diag["worst_sole_sliding"] == "rr"
    assert diag["worst_sole_start_s"] == 1
    assert diag["sole_cop_fore_aft_sliding_max"] == pytest.approx(0.95)
    assert diag["worst_sole_loaded_fraction"] == 0.5
    assert diag["worst_sole_signed_cop_fore_aft"] == pytest.approx(-0.9)
    trace.sole_contacts_mean[150:, 2] = 0
    diag = episode_hold_windows(trace, settle_steps=50)
    assert diag["sole_cop_fore_aft_sliding_max"] == 1
    assert diag["worst_sole_loaded_fraction"] == 0
    assert math.isnan(diag["worst_sole_signed_cop_fore_aft"])


def test_missing_force_and_airborne_support_have_distinct_readings():
    trace = statue_trace(100, n_feet=4)
    trace.leg_floor_mean[0, 0] = np.nan
    unmeasured = episode_hold_windows(trace, settle_steps=0)
    assert math.isnan(unmeasured["foot_load_share_sliding_min"])
    assert unmeasured["sole_cop_fore_aft_sliding_max"] == 0
    trace.leg_floor_mean[:] = 0
    trace.leg_down_frac[:] = 0
    airborne = episode_hold_windows(trace, settle_steps=0)
    assert airborne["foot_load_share_sliding_min"] == 0
    assert airborne["lightest_foot_sliding"] == ""
    assert airborne["lightest_window_all_feet_support"] == 0
    assert math.isnan(airborne["front_load_imbalance_sliding_max"])
    assert math.isnan(airborne["rear_load_imbalance_sliding_max"])


@pytest.mark.parametrize("settle", [1, 101])
def test_short_holds_keep_only_applicable_fields_unmeasured(settle):
    trace = statue_trace(100, n_feet=4)
    for boxes in (trace.labels, ()):
        if not boxes:
            trace.sole_corner_lift[:] = np.nan
        diag = episode_hold_windows(trace, settle_steps=settle)
        assert tuple(diag) == hold_window_fields(trace.labels, boxes)
        assert all(v == "" if key in TEXT_FIELDS else math.isnan(v) for key, v in diag.items())
        assert ("worst_sole_sliding" in diag) == bool(boxes)
    unknown = replace(statue_trace(), labels=("a", "b"))
    assert episode_hold_windows(unknown, settle_steps=0) == {}


@pytest.mark.parametrize("dt", [0.01, 0.02])
def test_biped_shift_straddling_two_fixed_seconds_is_visible_only_in_sliding_minimum(dt):
    second = round(1 / dt)
    trace = statue_trace(2 * second, dt=dt)
    trace.leg_floor_mean[:] = (50, 50)
    trace.leg_floor_mean[second // 2 : 3 * second // 2] = (30, 70)
    trace.sole_corner_lift[:] = np.nan
    row = episode_stance_metrics(trace, settle_steps=0)
    diag = episode_hold_windows(trace, settle_steps=0)
    assert row.min_foot_load_share == row.min_foot_load_share_windowed == 0.4
    assert diag["lightest_foot_start_s"] == 0.5
    assert diag["lightest_foot_sliding"] == "r"
    assert diag["foot_load_share_sliding_min"] == diag["r_lightest_window_share"] == 0.3
    assert diag["l_lightest_window_share"] == 0.7
    assert "front_load_imbalance_sliding_max" not in diag
    assert "sole_cop_fore_aft_sliding_max" not in diag


def test_biped_pad_coverage_distinguishes_loss_of_contact_from_edge_loading():
    trace = statue_trace(50, dt=0.02)
    trace.sole_cop[:, 0, 0] = -1
    for loaded in (True, False):
        if not loaded:
            trace.sole_contacts_mean[:, 0] = 0
        diag = episode_hold_windows(trace, settle_steps=0)
        assert tuple(diag) == hold_window_fields(trace.labels, trace.labels)
        assert diag["worst_sole_sliding"] == "r"
        assert diag["worst_sole_loaded_fraction"] == float(loaded)
        assert (
            diag["sole_cop_fore_aft_sliding_max"]
            == episode_stance_metrics(trace, settle_steps=0).max_sole_cop_fore_aft
            == 1
        )
        if loaded:
            assert diag["worst_sole_signed_cop_fore_aft"] == -1
        else:
            assert np.isnan(diag["worst_sole_signed_cop_fore_aft"])


@pytest.mark.parametrize("hz", [50, 100])
def test_25hz_amplitude_is_comparable_after_changing_the_decision_rate(hz):
    from environments.shared.action_statistics import action_oscillation

    # Identical held commands in physical time, including a ramp and opposite phases.
    ticks = np.arange(hz)
    signal = 0.3 * (-1.0) ** (ticks // (hz // 50))
    actions = np.column_stack((signal, -signal)) + ticks[:, None] / 1000
    values = action_oscillation(actions, hz)
    assert values["action_25hz_rms"] == pytest.approx(0.3)
    if hz == 100:
        assert action_oscillation(np.column_stack(((-1.0) ** ticks,)), hz)["action_25hz_rms"] == 0
    assert math.isnan(action_oscillation(actions[:-1], hz)["action_25hz_rms"])
