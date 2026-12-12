"""Regression checks on the candidate drive and battery envelopes."""

import mujoco
import numpy as np
import pytest

if __package__:
    from .layout_check import battery_probe, drive_sweep, gap, model, neutral, pilz_probe
else:
    from layout_check import battery_probe, drive_sweep, gap, model, neutral, pilz_probe


def forward(m):
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    return d


def test_known_clashes_and_fixed_centre_substitution():
    assert len({a for a, _ in neutral(model("adopted"))}) == 10
    hits = neutral(model("probe_hind"))
    assert {a for a, _ in hits} == {f"{side}_hind_x4_pitch_stator" for side in ("left", "right")}
    assert hits["left_hind_x4_pitch_stator", "pelvic_crossmember"] < -4


@pytest.mark.parametrize(
    "name,kg,diameter,drive_gap",
    [
        ("repacked", 13.452593, 0.055, 14),
        ("upgraded", 15.292593, 0.080, 3.5),
    ],
)
def test_drive_and_battery_envelopes(name, kg, diameter, drive_gap):
    m = model(name)
    assert m.body_mass.sum() == pytest.approx(kg)
    assert not neutral(m)
    for side in ("left", "right"):
        for station in ("pitch", "flexion"):
            motor = f"{side}_hind_x4_{station}_stator"
            assert m.geom(motor).size[0] * 2 == pytest.approx(diameter)
            np.testing.assert_allclose(m.geom(motor).size, m.geom(motor + "_collision").size)
            np.testing.assert_allclose(m.geom(motor).pos, m.geom(motor + "_collision").pos)
    gaps = drive_sweep(m, 9)
    assert gaps["drive"] == pytest.approx(drive_gap, abs=0.05)
    assert gaps["pack"] > 30
    d = forward(m)
    assert gap(m, d, "gtech_6s_3300_1", "gtech_6s_3300_2") == pytest.approx(10)
    assert abs(d.subtree_com[1, 1]) < 1e-6
    np.testing.assert_allclose(d.site("imu").xpos, d.geom("trunk_imu").xpos)
    adopted = forward(model("adopted"))
    for site in ("left_fore_toe", "right_fore_toe", "left_hind_toe", "right_hind_toe", "frill_crown", "tail_tip"):
        np.testing.assert_allclose(d.site(site).xpos, adopted.site(site).xpos)


def test_maximum_pack_dimensions():
    gaps = {part: mm for mm, part in battery_probe()}
    assert gaps["gtech_6s_3300_2"] == pytest.approx(8.0)
    assert min(gaps.values()) > 2


def test_relay_only_probe():
    assert pilz_probe()[0] >= 5.9
