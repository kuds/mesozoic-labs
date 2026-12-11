"""Validate expressive control ranges, mass accounting and observed foot order."""

import csv
from pathlib import Path

import numpy as np
import pytest

if __package__:
    from . import expression as ex
    from .trials import build
else:
    import expression as ex
    from trials import build


@pytest.mark.parametrize("name", ex.MOVES)
def test_accessory_commands(name):
    s = ex.Performance(name)
    g, cycles = ex.MOVES[name]
    m = s.model(ex.NOMINAL, g)
    cmd = np.array([s.controls(t, 1) for t in np.arange(-0.02, 6 + cycles * g.period, 0.01)])
    assert (cmd >= m.actuator_ctrlrange[12:, 0]).all()
    assert (cmd <= m.actuator_ctrlrange[12:, 1]).all()
    assert cmd[:, 5].max() > np.deg2rad(43)
    np.testing.assert_allclose(cmd[:, 5], cmd[:, 6])
    np.testing.assert_allclose(m.actuator_forcerange[12:, 1], 0.70 * ex.STALL)


def test_mass_accounting():
    g = ex.MOVES["notice"][0]
    orig = build(ex.NOMINAL, g)
    s = ex.Performance("notice")
    extra = s.model(ex.NOMINAL, g)
    assert extra.nu == 19
    assert orig.nu == 16
    assert extra.body_subtreemass[extra.body("head").id] == pytest.approx(orig.body_subtreemass[orig.body("head").id])
    for m in [extra, s.model(ex.Trim("test", face_kg=0.10, tail_kg=0.075), g)]:
        assert m.body_mass.sum() == pytest.approx(15.5)
        np.testing.assert_allclose(m.actuator_forcerange[:12], orig.actuator_forcerange[:12])
        for name in ("jaw", "left_lid", "right_lid"):
            gid = m.geom(name + "_inertia").id
            assert m.geom_contype[gid] == m.geom_conaffinity[gid] == 0


@pytest.mark.parametrize("name", ["notice", "amble", "follow", "purposeful"])
def test_nominal_kinematics(name):
    row, axes = ex.measure(ex.NOMINAL, name)
    assert not (row["fell"] or row["body_contact"] or row["self_contact"] or row["overtravel_deg"])
    assert row["any_air_ms"] == row["clamp_share"] == 0
    assert max(row[k] for k in ("gear_fraction", "rms_fraction", "servo_util", "servo_rms_ratio")) < 0.8
    assert row["stop_min_N"] > 5
    m = ex.Performance(name).model(ex.NOMINAL, ex.MOVES[name][0])
    for a in axes:
        lo, hi = np.rad2deg(m.joint(a["axis"]).range)
        assert lo <= a["min_deg"] <= a["max_deg"] <= hi
    if name == "notice":
        assert axes[1]["min_deg"] < -20 and axes[4]["max_deg"] > 10
        assert row["least_duty"] == 1
    else:
        assert row["four_beat"]
    if name == "purposeful":
        assert row["three_support_share"] > 0.99 and 0.16 < row["mps"] < 0.18


def test_expression_evidence():
    for suffix, n in (("", 112), ("_sensitivity", 30)):

        def read(table):
            with (Path(__file__).parent / "results" / f"{table}{suffix}.csv").open() as f:
                return list(csv.DictReader(f))

        motions = read("expression")
        servos = read("servos")
        assert len(motions) == n
        assert all(r["fell"] == "False" for r in motions)
        assert len(servos) == n * len(ex.AXES)
        for i, motion in enumerate(motions):
            group = servos[i * len(ex.AXES) : (i + 1) * len(ex.AXES)]
            assert tuple(r["axis"] for r in group) == ex.AXES
            assert all(r[k] == motion[k] for r in group for k in ("case", "motion", "animated"))
            assert float(motion["servo_util"]) == pytest.approx(max(float(r["util"]) for r in group), abs=0.000006)
