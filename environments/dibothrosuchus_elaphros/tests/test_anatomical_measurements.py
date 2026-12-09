"""Regression for the earlier head that was too narrow to enclose IVPP V 7907."""

import pytest

from environments.dibothrosuchus_elaphros.scripts.measure_anatomy import measure


def test_restored_head_breadth():
    # Wu & Chatterjee (1993), table 1: 97 mm across the quadrates, 68 mm
    # across an 86 mm long muzzle. Allow 10% for skin and restoration.
    measured = measure()
    assert measured["visible_head_xyz_spans_m"][1] == pytest.approx(0.097, rel=0.10)
    assert measured["upper_snout_width_86_mm_behind_tip_m"] == pytest.approx(0.068, rel=0.10)
