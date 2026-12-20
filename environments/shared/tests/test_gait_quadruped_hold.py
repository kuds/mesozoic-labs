"""Regressions for report-only quadruped Hold measurements on known floor forces."""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest

from environments.shared.gait.quadruped_hold import (
    TEXT_FIELDS,
    episode_quadruped_hold,
    quadruped_hold_fields,
)
from environments.shared.gait.stance_metrics import episode_stance_metrics

from .test_gait_stance_metrics import statue_trace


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

    diag = episode_quadruped_hold(trace, settle_steps=settle)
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
    diag = episode_quadruped_hold(trace, settle_steps=0)
    assert diag["lightest_foot_sliding"] == "rl"
    assert diag["front_load_imbalance_sliding_max"] == pytest.approx(35 / 55)
    assert diag["rear_load_imbalance_sliding_max"] == pytest.approx(35 / 45)
    assert diag["fr_lightest_window_share"] + diag["rr_lightest_window_share"] == pytest.approx(0.5)


def test_box_pressure_has_its_own_timing_and_separates_loaded_edge_from_no_contact():
    trace = statue_trace(250, n_feet=4)
    trace.sole_cop[:50, 0, 0] = 1
    trace.sole_cop[150:, 2, 0] = -0.9
    trace.sole_contacts_mean[150::2, 2] = 0
    diag = episode_quadruped_hold(trace, settle_steps=50)
    assert diag["lightest_foot_start_s"] == 0
    assert diag["worst_sole_sliding"] == "rr"
    assert diag["worst_sole_start_s"] == 1
    assert diag["sole_cop_fore_aft_sliding_max"] == pytest.approx(0.95)
    assert diag["worst_sole_loaded_fraction"] == 0.5
    assert diag["worst_sole_signed_cop_fore_aft"] == pytest.approx(-0.9)
    trace.sole_contacts_mean[150:, 2] = 0
    diag = episode_quadruped_hold(trace, settle_steps=50)
    assert diag["sole_cop_fore_aft_sliding_max"] == 1
    assert diag["worst_sole_loaded_fraction"] == 0
    assert math.isnan(diag["worst_sole_signed_cop_fore_aft"])


def test_missing_force_and_airborne_support_have_distinct_readings():
    trace = statue_trace(100, n_feet=4)
    trace.leg_floor_mean[0, 0] = np.nan
    unmeasured = episode_quadruped_hold(trace, settle_steps=0)
    assert math.isnan(unmeasured["foot_load_share_sliding_min"])
    assert unmeasured["sole_cop_fore_aft_sliding_max"] == 0
    trace.leg_floor_mean[:] = 0
    trace.leg_down_frac[:] = 0
    airborne = episode_quadruped_hold(trace, settle_steps=0)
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
        diag = episode_quadruped_hold(trace, settle_steps=settle)
        assert tuple(diag) == quadruped_hold_fields(trace.labels, boxes)
        assert all(v == "" if key in TEXT_FIELDS else math.isnan(v) for key, v in diag.items())
        assert ("worst_sole_sliding" in diag) == bool(boxes)
    assert episode_quadruped_hold(statue_trace(), settle_steps=0) == {}
