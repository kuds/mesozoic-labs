"""End-to-end electrical, pack and thermal reporting on synthetic signals."""

import json
import math
from dataclasses import replace

import numpy as np
import pytest

from environments.shared.gait.robot_ratings import rating_profile
from environments.shared.model_id import ModelId
from environments.shared.robot_calibration import estimate_episode, fit_calibration, load_bench
from environments.shared.robot_hardware import resolve_hardware
from environments.shared.tests.robot_bench_fixture import AMBIENT, DT, bench_bundle

TRIKE = ModelId("triceratops_horridus", "robot")
NAMES = tuple(rating_profile(TRIKE, 2)["drives"])


@pytest.fixture
def profile():
    return fit_calibration(bench_bundle(), TRIKE, 2)


def _current(watts):
    # Solve P = (48 - 0.02 I) I at the low-current root.
    return (48 - math.sqrt(48**2 - 4 * 0.02 * watts)) / 0.04


def test_synchronized_pack_and_separate_drive_temperatures(profile):
    assert profile["evidence"] == "synthetic"
    assert profile["profile_id"]
    assert len(NAMES) == 12
    # Half the drives take turns motoring at +8 W while the others hold.
    # All then brake at -8 W. Each segment lasts 10 ms.
    torque = np.full((30, 12), 2.0)
    speed = np.zeros_like(torque)
    speed[:10, :6] = speed[10:20, 6:] = 4.0
    speed[20:] = -4.0
    drives, bus = estimate_episode(profile, NAMES, torque, speed, DT)
    json.dumps([profile, drives, bus], allow_nan=False)
    assert bus["power_status"] == "validated"
    assert bus["profile_id"] == profile["profile_id"]
    assert json.loads(bus["excluded_loads_json"]) == ["compute", "neck", "tail"]
    hold, motion, braking = 0.9, 2.26, 3.06  # W of heat in each state
    discharge_w = 6 * (8 + motion) + 6 * hold
    regen_w = 12 * (8 - braking)
    assert bus["peak_bus_a"] == pytest.approx(_current(discharge_w))
    assert bus["peak_regen_a"] == pytest.approx(-_current(-regen_w))
    assert bus["peak_sag_v"] == pytest.approx(0.02 * _current(discharge_w))
    assert bus["energy_wh"] == pytest.approx((2 * discharge_w - regen_w) * 0.01 / 3600)
    phase = {"fl_flexion": 8, "fr_flexion": 8, "rl_flexion": 6, "rr_flexion": 6}
    for i, (name, drive) in enumerate(zip(NAMES, drives, strict=True)):
        assert drive["actuator"] == name
        assert drive["phase_peak_a"] == pytest.approx(phase.get(name, 4))
        assert drive["loss_energy_j"] == pytest.approx((hold + motion + braking) * 0.01)
        # Closed-form peak at the end of the braking segment. Equal heat
        # totals in the two halves must still produce different temperatures.
        first, second = (motion, hold) if i < 6 else (hold, motion)
        for channel, resistance, tau, limit in (("case", 1, 0.015, 26), ("winding", 2, 0.010, 30)):
            decay = math.exp(-0.01 / tau)
            peak = AMBIENT + resistance * (1 - decay) * (first * decay**2 + second * decay + braking)
            assert drive[f"{channel}_peak_c"] == pytest.approx(peak)
            assert drive[f"{channel}_headroom_c"] == pytest.approx(limit - peak)
        assert drive["case_headroom_c"] < 0
        assert drive["case_cooldown_s"] == pytest.approx(0.015 * math.log(drive["case_peak_c"] - AMBIENT))


def test_stationary_hold_starts_cold_after_another_episode(profile):
    torque = np.full((30, 12), 2.0)
    zeros = np.zeros_like(torque)
    estimate_episode(profile, NAMES, torque, np.full_like(torque, 4.0), DT)
    drives, bus = estimate_episode(profile, NAMES, torque, zeros, DT)
    assert bus["energy_wh"] == pytest.approx(12 * 0.9 * 0.03 / 3600)
    assert bus["peak_regen_a"] == 0
    for drive in drives:
        assert drive["case_peak_c"] == pytest.approx(AMBIENT + 0.9 * (1 - math.exp(-0.03 / 0.015)))


@pytest.mark.parametrize("bad_columns, status", [(1, "partial"), (12, "unavailable")])
def test_out_of_range_drive_never_produces_a_partial_pack_total(profile, bad_columns, status):
    torque = np.ones((10, 12))
    torque[-1, :bad_columns] = 3.1
    drives, bus = estimate_episode(profile, NAMES, torque, np.zeros_like(torque), DT)
    assert bus["power_status"] == status
    assert bus["power_reason"]
    assert bus["peak_bus_a"] is None and bus["energy_wh"] is None
    for drive in drives[:bad_columns]:
        assert drive["phase_peak_a"] is None and drive["case_peak_c"] is None
    for drive in drives[bad_columns:]:
        assert drive["phase_peak_a"] > 0 and drive["case_peak_c"] > AMBIENT


def test_no_duration_extrapolation(profile):
    torque = np.ones((61, 12))  # one step beyond every pack and active thermal trial
    drives, bus = estimate_episode(profile, NAMES, torque, np.zeros_like(torque), DT)
    assert bus["power_status"] == "partial" and bus["energy_wh"] is None
    for drive in drives:
        assert drive["phase_peak_a"] > 0
        assert drive["case_peak_c"] is None and drive["winding_headroom_c"] is None


def test_thermal_intervals_average_loss_and_reject_a_partial_tail(profile):
    # Alternating 0 and 2 N m at twice the sensor rate dissipates
    # (0.1 + 0.9)/2 W. Averaging torque first would predict only 0.3 W.
    torque = np.tile([[0.0], [2.0]], (10, 12))
    drives, _ = estimate_episode(profile, NAMES, torque, np.zeros_like(torque), DT / 2)
    assert drives[0]["case_peak_c"] == pytest.approx(AMBIENT + 0.5 * (1 - math.exp(-0.01 / 0.015)))
    short = torque[:-1]
    drives, _ = estimate_episode(profile, NAMES, short, np.zeros_like(short), DT / 2)
    assert drives[0]["case_peak_c"] is None and drives[0]["case_reason"]


@pytest.mark.parametrize("missing", ["battery", "forelegs"])
def test_partial_calibration_keeps_phase_and_heat_without_bus_estimates(missing):
    bundle = bench_bundle()
    if missing == "battery":
        del bundle["battery"]
    else:
        bundle["groups"].pop()
    profile = fit_calibration(bundle, TRIKE, 2)
    torque = np.ones((10, 12))
    drives, bus = estimate_episode(profile, NAMES, torque, np.zeros_like(torque), DT)
    assert bus["power_status"] == "partial" and bus["energy_wh"] is None
    direct = drives[NAMES.index("fl_roll")]
    assert direct["phase_peak_a"] == pytest.approx(2)
    assert direct["case_peak_c"] > AMBIENT and direct["drive_peak_bus_a"] is None
    assert (drives[NAMES.index("fl_flexion")]["phase_peak_a"] is None) == (missing == "forelegs")


def test_solved_pack_voltage_must_also_be_supported_by_drives():
    bundle = bench_bundle()
    # A single narrow-voltage group invalidates a shared pack estimate
    # after solving for voltage drop under all twelve simultaneous loads.
    group = bundle["groups"][0]
    for trial in group["fit"] + group["validation"]:
        if trial["kind"] != "cooling":
            watts = np.multiply(trial["voltage_v"], trial["bus_a"])
            trial["voltage_v"] = [48.0] * len(watts)
            trial["bus_a"] = (watts / 48.0).tolist()
    profile = fit_calibration(bundle, TRIKE, 2)
    torque = np.full((10, 12), 2.0)
    _, bus = estimate_episode(profile, NAMES, torque, 2 * torque, DT)
    assert bus["power_status"] == "partial"
    assert bus["peak_bus_a"] is None and bus["peak_sag_v"] is None


def test_unmeasured_winding_has_no_estimate_or_margin():
    bundle = bench_bundle()
    group = bundle["groups"][0]
    del group["limits_c"]["winding"], group["tolerances"]["winding_c"]
    for trial in group["fit"] + group["validation"]:
        del trial["winding_c"]
    profile = fit_calibration(bundle, TRIKE, 2)
    torque = np.ones((10, 12))
    drives, _ = estimate_episode(profile, NAMES, torque, np.zeros_like(torque), DT)
    direct = drives[NAMES.index("fl_roll")]
    assert direct["case_peak_c"] > AMBIENT
    assert direct["winding_peak_c"] is None and direct["winding_headroom_c"] is None
    assert drives[NAMES.index("fl_flexion")]["winding_peak_c"] > AMBIENT


@pytest.mark.parametrize(
    "model_id, revision",
    [(TRIKE, 3), (ModelId("compsognathus_longipes", "robot"), 2), (ModelId(TRIKE.species, "anatomical"), 2)],
)
def test_wrong_plant_or_revision_is_rejected(model_id, revision):
    with pytest.raises(ValueError):
        fit_calibration(bench_bundle(), model_id, revision)


def test_profile_id_tracks_hardware_assumptions_and_raw_measurements(profile):
    bundle = json.loads(json.dumps(bench_bundle(), sort_keys=True))
    assert fit_calibration(bundle, TRIKE, 2)["profile_id"] == profile["profile_id"]
    bundle["groups"][0]["mount"] = "different fixture"
    remounted = fit_calibration(bundle, TRIKE, 2)["profile_id"]
    assert remounted != profile["profile_id"]
    bundle["groups"][0]["validation"][0]["phase_a"][0] += 0.001
    assert fit_calibration(bundle, TRIKE, 2)["profile_id"] != remounted


def test_calibration_id_binds_the_resolved_hardware_even_with_identical_inputs(profile):
    hardware = resolve_hardware(TRIKE, 2)
    modified = replace(hardware, hardware_revision="other-mount")
    changed = fit_calibration(bench_bundle(), TRIKE, 2, hardware=modified)
    assert profile["hardware_digest"] == hardware.digest
    assert changed["hardware_digest"] == modified.digest
    assert changed["profile_id"] != profile["profile_id"]
    with pytest.raises(ValueError, match="supported robot"):
        fit_calibration(bench_bundle(), TRIKE, 2, hardware=None)


def test_live_import_requires_explicit_matching_profile_and_topology(tmp_path):
    hardware = resolve_hardware(TRIKE, 2)
    # Simulate the declarations a caller could make. A matching model and
    # installation label alone must never enable the return path on this robot.
    bundle = dict(bench_bundle(), evidence="bench")
    for group in bundle["groups"]:
        group["mount"] = hardware.drives[group["actuators"][0]].mount
    path = tmp_path / "invalid.json"
    for fields, reason in (
        ({}, "hardware_digest"),
        ({"hardware_digest": "stale"}, "hardware_digest"),
        ({"hardware_digest": hardware.digest, "hardware_revision": "old"}, "hardware revision"),
        ({"hardware_digest": hardware.digest}, "power_path"),
    ):
        path.write_text(json.dumps({**bundle, **fields}))
        with pytest.raises(ValueError, match=reason):
            load_bench(path, TRIKE, 2)


def test_claimed_installation_still_needs_matching_mount_and_voltage(tmp_path):
    # Exercise the importer with synthetic data in a temporary directory only.
    hardware = resolve_hardware(TRIKE, 2)
    bundle = dict(bench_bundle(), evidence="bench", hardware_digest=hardware.digest)
    del bundle["battery"]
    for group in bundle["groups"]:
        group["mount"] = hardware.drives[group["actuators"][0]].mount
    path = tmp_path / "fixture.json"
    path.write_text(json.dumps(bundle))
    assert load_bench(path, TRIKE, 2)["hardware_digest"] == hardware.digest

    direct = bundle["groups"][0]
    direct["mount"] = "plastic"
    with pytest.raises(ValueError, match="mount mismatch"):
        fit_calibration(bundle, TRIKE, 2)
    direct["mount"] = hardware.drives[direct["actuators"][0]].mount
    for row in direct["fit"] + direct["validation"]:
        if row["kind"] != "cooling":
            row["voltage_v"] = [v / 4 for v in row["voltage_v"]]
            row["bus_a"] = [a * 4 for a in row["bus_a"]]
    with pytest.raises(ValueError, match="rail voltage"):
        fit_calibration(bundle, TRIKE, 2)


def test_calibration_cannot_pool_different_rails():
    hardware = resolve_hardware(TRIKE, 2)
    for assigned, message in ((["fl_roll"], "mix power rails"), (["fl_flexion", "fr_flexion"], "single drive rail")):
        profile = replace(
            hardware,
            rails={**hardware.rails, "aux": 48.0},
            drive_rails={**hardware.drive_rails, **dict.fromkeys(assigned, "aux")},
        )
        with pytest.raises(ValueError, match=message):
            fit_calibration(bench_bundle(), TRIKE, 2, hardware=profile)


@pytest.mark.parametrize("actuator", ["unknown_drive", "fl_flexion", "rl_flexion"])
def test_reject_unknown_component_or_transmission_mapping(actuator):
    bundle = bench_bundle()
    direct, rear, fore = bundle["groups"]
    # Swap both names to preserve one-to-one coverage for the mismatch cases.
    for other in (rear, fore):
        if actuator in other["actuators"]:
            other["actuators"][other["actuators"].index(actuator)] = direct["actuators"][0]
    direct["actuators"][0] = actuator
    with pytest.raises(ValueError):
        fit_calibration(bundle, TRIKE, 2)


@pytest.mark.parametrize("channel", ["phase_a", "case_c", "winding_c", "voltage_v"])
def test_predeclared_tolerances_gate_profile_creation(channel):
    bundle = bench_bundle()
    source = bundle["battery"] if channel == "voltage_v" else bundle["groups"][0]
    source["validation"][0][channel][-1] += 0.1
    with pytest.raises(ValueError):
        fit_calibration(bundle, TRIKE, 2)


def test_held_out_winding_validation_propagates_loss_error():
    bundle = bench_bundle()
    hold = bundle["groups"][0]["validation"][0]
    # A 9 mW bias passes the 10 mW electrical tolerance. The winding
    # follows the measured loss exactly, but the end-to-end prediction
    # misses by up to 18 mK, beyond its 10 mK temperature tolerance.
    hold["loss_w"] = [watts + 0.009 for watts in hold["loss_w"]]
    hold["bus_a"] = [watts / volts for watts, volts in zip(hold["loss_w"], hold["voltage_v"], strict=True)]
    hold["winding_c"] = [
        temp + 0.018 * (1 - math.exp(-step * DT / 0.010)) for step, temp in enumerate(hold["winding_c"])
    ]
    with pytest.raises(ValueError, match="winding validation"):
        fit_calibration(bundle, TRIKE, 2)


def test_live_loader_requires_observations_even_for_a_profile_labeled_bench(tmp_path, profile):
    path = tmp_path / "fitted.json"
    path.write_text(json.dumps({**profile, "evidence": "bench"}), encoding="utf-8")
    with pytest.raises(ValueError, match="schema"):
        load_bench(path, TRIKE, 2)


@pytest.mark.parametrize("target", ["drive", "battery"])
@pytest.mark.parametrize("overlap", ["id", "data"])
def test_held_out_trials_cannot_be_reused(target, overlap):
    bundle = bench_bundle()
    source = bundle["battery"] if target == "battery" else bundle["groups"][0]
    train, held = source["fit"][0], source["validation"][0]
    if overlap == "id":
        held["id"] = train["id"]
    else:
        source["validation"][0] = {**train, "id": held["id"]}
    with pytest.raises(ValueError):
        fit_calibration(bundle, TRIKE, 2)


def test_pack_return_path_is_explicit_and_isolated_bus_cannot_credit_braking():
    bundle = bench_bundle()
    pack = bundle["battery"]
    del pack["power_path"]
    with pytest.raises(ValueError, match="power_path"):
        fit_calibration(bundle, TRIKE, 2)
    pack["power_path"] = "discharge_only"
    for split in ("fit", "validation"):
        row = pack[split][0]
        row["bus_a"] = [max(0, a) for a in row["bus_a"]]
        row["voltage_v"] = [48 - 0.02 * amps for amps in row["bus_a"]]
    profile = fit_calibration(bundle, TRIKE, 2)
    torque = np.full((10, 12), 2.0)
    drives, bus = estimate_episode(profile, NAMES, torque, -2 * torque, DT)
    assert bus["power_path"] == "discharge_only"
    assert "reverse power" in bus["power_reason"]
    assert bus["peak_regen_a"] is bus["energy_wh"] is None
    assert all(row["voltage_basis"] == "reference" for row in drives)
    velocity = 2 * torque
    velocity[:, :6] *= -1
    drives, bus = estimate_episode(profile, NAMES, torque, velocity, DT)
    assert bus["power_status"] == "validated" and bus["peak_regen_a"] == 0
    assert all(row["voltage_basis"] == "shared_bus" for row in drives)
