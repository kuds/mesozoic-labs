"""The hardware readings tool (``rl/analysis/hardware_readings.py``): H1 (E3's heat rule at 35 C), H2 (E2(a)'s speed
check at r = 1.0 on every drive) and H3 (E1's clash logging), each computed by the frozen ``sim/candidate_checks.py``.
Simulation and desk only; nothing trains here. The readings are checked on the build's stored demo courses against
E3's committed figures, on synthetic histograms against E2(a)'s own function, on the packaging record's overlap pose
against E1's stop rule, and end to end on a tiny untrained policy with episodes shortened to about 2 s (the tool's
own runs use 20 s), once in a fresh process through a ``TRIKE_ENV_DIR`` copy of the env. Run by hand:
    python -m pytest hardware/triceratops_build/rl/tests/test_hardware_readings.py
"""

from __future__ import annotations

import ast
import copy
import functools
import json
import os
import re
import subprocess
import sys

import numpy as np
import pytest

from conftest import RL_DIR

sys.path.insert(0, str(RL_DIR / "analysis"))
import hardware_readings as H  # noqa: E402

C = H.C
DEMO = RL_DIR / "analysis" / "results" / "d22" / "demo"
E3 = json.loads((H.CANDIDATES / "E3" / "e3_summary.json").read_text())


def _record(tmp_path, model="trike60_C_closed_capsule_fore128.xml", zip_name="trike60_100_steps.zip",
            pkl_name="trike60_vecnormalize_100_steps.pkl"):
    (tmp_path / zip_name).write_bytes(b"not loaded")
    (tmp_path / pkl_name).write_bytes(b"not loaded")
    (tmp_path / "run_record.json").write_text(json.dumps(
        {"settings": {"env_config": {"model_path": model}, "net": [8, 8], "log_std_init": -1.6, "seed": 0}}))
    return tmp_path / zip_name, tmp_path / pkl_name


# ----------------------------------------------------------------------------------------------------- refusals
def test_refuses_another_model_a_mismatched_pair_and_a_missing_record(tmp_path):
    for sub in ("ok", "other", "pair"):
        (tmp_path / sub).mkdir()
    zp, pk = _record(tmp_path / "ok")
    b = H.load_bundle(zp, pk)
    assert b["steps"] == 100 and b["zip_sha256"] == C.sha256_file(zp) and b["record"].name == "run_record.json"
    zp, pk = _record(tmp_path / "other", model="trike60_C_closed_capsule.xml")
    with pytest.raises(H.Refusal, match="adopted model"):
        H.load_bundle(zp, pk)
    zp, pk = _record(tmp_path / "pair", pkl_name="trike60_vecnormalize_200_steps.pkl")
    with pytest.raises(H.Refusal, match="not a pair"):
        H.load_bundle(zp, pk)
    (tmp_path / "pair" / "run_record.json").unlink()
    with pytest.raises(H.Refusal, match="run_record"):
        H.load_bundle(tmp_path / "pair" / "trike60_100_steps.zip", tmp_path / "pair" / "trike60_100_steps.zip")


def test_refuses_when_the_frozen_code_changed(monkeypatch, tmp_path, capsys):
    assert H.check_frozen_code()[:16] == H.FROZEN_SHA16 == "008aa308debdf1b6"
    monkeypatch.setattr(H, "FROZEN_SHA16", "0" * 16)
    with pytest.raises(H.Refusal, match="frozen"):
        H.check_frozen_code()
    zp, pk = _record(tmp_path)
    assert H.main(["--zip", str(zp), "--vecnormalize", str(pk), "--out", str(tmp_path / "out")]) == 2
    assert "REFUSED" in capsys.readouterr().err and not (tmp_path / "out" / "hardware_readings.json").exists()


# ----------------------------------------------------------------------------------------------------------- H1
def test_h1_on_a_stored_course_is_e3s_figure_exactly():
    """fore128-s0's stored demo course (seed0 700000) gives E3's committed C1, C2, deciding drive and even split."""
    h = H.heat_reading({700000: json.loads((DEMO / "fore128-s0" / "demo_course.json").read_text())})
    got, want = h["courses"]["700000"], E3["courses"]["fore128-s0@700000"]
    for k in ("C1_c", "C1_joint", "C1_by_tc_c", "C2", "C2_joint", "deciding", "even_split_C2", "even_split_C1_c"):
        assert got[k] == want[k], k
    assert got["meets_on_course"] and h["worst_C1_c"] == want["C1_c"]
    assert not h["e3_rule_met_on_both_courses"]          # one course is not E3's two
    assert h["loop"]["walk_command_mps"] == 0.25 and h["lines"] == {"C1_c": 90.0, "C2": 0.8}
    assert h["loop"]["segments"] == [["walk_0.25", 90.0], ["stand", 30.0]] and got["unstable_segments"] == []


def test_h1_states_the_loop_it_reads_and_refuses_a_course_on_another(monkeypatch):
    """The loop is E3's (its runner's LOOP); the stated walking speed is that loop's walking segment's command in
    demo_course.SEGMENTS; a course whose own loop field is another loop is not read."""
    import demo_course
    e3_runner = (H.CANDIDATES / "runners" / "E3" / "run_e3.py").read_text()
    assert H.LOOP == ast.literal_eval(re.search(r"^LOOP = (.+)$", e3_runner, re.M).group(1))
    assert H.loop_walk_mps() == demo_course.SEGMENTS[H.LOOP[0][0]] == 0.25
    stored = json.loads((DEMO / "fore128-s0" / "demo_course.json").read_text())
    assert stored["loop"] == [list(x) for x in H.LOOP]
    monkeypatch.setattr(H, "LOOP", [("walk_0.15", 90.0), ("stand", 30.0)])
    assert H.loop_walk_mps() == 0.15
    with pytest.raises(ValueError, match="loop"):
        H.heat_reading({700000: stored})


def test_h1_rule_needs_both_courses_and_no_fallen_segment():
    s3 = json.loads((DEMO / "fore128-s3" / "demo_course.json").read_text())
    fell = copy.deepcopy(s3)
    fell["valid"], fell["fallen_segments"] = False, ["walk_0.15"]
    h = H.heat_reading({700000: s3, 710000: fell})
    a, b = h["courses"]["700000"], h["courses"]["710000"]
    assert a["C1_c"] == E3["courses"]["fore128-s3@700000"]["C1_c"] and not a["C1_pass"] and not a["C2_pass"]
    assert a["why_not"] == "C1, C2 over the line" and not h["e3_rule_met_on_both_courses"]
    assert b["C1_c"] == a["C1_c"] and not b["meets_on_course"]         # figures kept, the course does not count
    early = copy.deepcopy(s3)
    early["segments"]["stand"]["measured"] = False
    r = H.heat_reading({700000: early})["courses"]["700000"]
    assert not r["measured"] and not r["meets_on_course"] and "before the measuring window" in r["why_not"]


# ----------------------------------------------------------------------------------------------------------- H2
def _speed_logs(rng, rpm_bin=0.1, nbins=3001):
    acts = list(C.LEG_ACTUATORS)
    logs = []
    for blk, seeds in C.E1_BLOCKS.items():
        for cond in H.SPEED_CONDITIONS:
            for s in seeds:
                h = np.zeros((12, nbins), dtype=np.int64)
                for i in range(12):
                    centre = 50 + 20 * i + (100 if cond == "walk_0.25" else 0)
                    idx = np.clip(rng.normal(centre, 60, size=4000).astype(int), 0, nbins - 1)
                    np.add.at(h[i], idx, 1)
                peak = (np.flatnonzero(h.sum(0))[-1] + 0.5) * rpm_bin * np.ones(12)
                logs.append({"condition": cond, "block": blk, "seed": s, "fell": False, "actuators": acts,
                             "rpm_hist": h, "rpm_peak": peak + 0.01 * np.arange(12), "rpm_bin": rpm_bin})
    return logs


def test_h2_is_e2as_check_on_its_drives_and_reads_the_rolls_too():
    logs = _speed_logs(np.random.default_rng(0))
    h = H.speed_reading(logs)
    acts = list(C.LEG_ACTUATORS)
    for blk in ("A", "B"):
        sel = {c: [lg for lg in logs if lg["block"] == blk and lg["condition"] == c] for c in H.SPEED_CONDITIONS}
        hists = {c: np.sum([lg["rpm_hist"] for lg in v], axis=0) for c, v in sel.items()}
        pk = [lg["rpm_peak"] for c in ("walk_0.25", "stand") for lg in sel[c]]
        e2a = C.e2a_speed_check([hists["walk_0.25"], hists["stand"]], [0.75, 0.25], pk, 0.1, acts, "both", 1.0)
        for d, p99, peak in zip(e2a["drives"], e2a["p99_rpm"], e2a["peak_rpm"]):
            assert h["blocks"][blk]["drives"][d]["p99_rpm"] == p99 and h["blocks"][blk]["drives"][d]["peak_rpm"] == peak
        assert set(h["blocks"][blk]["drives"]) == set(acts) and len(acts) == 12
        assert {"left_fore_roll", "right_hind_roll"} <= set(h["blocks"][blk]["drives"])
        assert h["blocks"][blk]["seeds"] == list(C.E1_BLOCKS[blk])
        assert set(h["blocks"][blk]["walk_0.15_beside"]["p99_rpm"]) == set(acts)
    assert h["lines"] == {"p99_rpm": 83.0, "peak_rpm": pytest.approx(91.3)}


def test_h2_lines_and_the_largest_r():
    logs = _speed_logs(np.random.default_rng(1))
    h = H.speed_reading(logs)
    d = h["blocks"]["A"]["drives"]["left_fore_flexion"]
    assert d["largest_r_the_check_allows"] == pytest.approx(min(83.0 / d["p99_rpm"], 91.3 / d["peak_rpm"]))
    for lg in logs:                                         # one walking episode of block B peaks at 91.4 rpm
        if lg["block"] == "B" and lg["condition"] == "walk_0.25" and lg["seed"] == 710001:
            lg["rpm_peak"] = lg["rpm_peak"].copy()
            lg["rpm_peak"][3] = 91.4
    h = H.speed_reading(logs)
    bad = h["blocks"]["B"]["drives"][C.LEG_ACTUATORS[3]]
    assert not bad["peak_pass"] and bad["p99_pass"] and not h["blocks"]["B"]["pass_every_drive"]
    assert h["blocks"]["A"]["pass_every_drive"] and not h["pass_every_drive_both_blocks"]
    assert h["blocks"]["B"]["worst_peak"] == (91.4, C.LEG_ACTUATORS[3])
    # E2(a) takes the peak over the walking AND the standing episodes, not over walking at 0.15 m/s
    for lg in logs:
        if lg["block"] == "A" and lg["seed"] == 700002 and lg["condition"] in ("stand", "walk_0.15"):
            lg["rpm_peak"] = lg["rpm_peak"].copy()
            lg["rpm_peak"][5] = 88.0 if lg["condition"] == "stand" else 95.0
    a = H.speed_reading(logs)["blocks"]["A"]
    walk_peaks = max(float(np.max(lg["rpm_peak"])) for lg in logs if lg["block"] == "A" and lg["condition"] == "walk_0.25")
    assert walk_peaks < 88.0 and a["worst_peak"] == (88.0, C.LEG_ACTUATORS[5]) and a["pass_every_drive"]
    assert a["walk_0.15_beside"]["peak_rpm"][C.LEG_ACTUATORS[5]] == 95.0
    assert not a["walk_0.15_beside"]["pass_every_drive"]


def _md_skeleton(readings: dict) -> dict:
    """The fields ``markdown`` reads besides the readings."""
    return {"label": "t", "date": "2026-11-28", "tool_sha256": "0" * 64, "readings": readings, "git": {},
            "provenance": {"commit": None, "environment": {}}, "model": {"path": "m", "sha256": "0" * 64},
            "policy": {"zip": "z", "zip_sha256": "0" * 64, "vecnormalize": "v", "vecnormalize_sha256": "0" * 64,
                       "run_record": "r", "run_record_sha256": "0" * 64, "inputs": 57}}


def test_h2_does_not_read_a_block_with_an_unstable_episode():
    """As E2(a), which took no speed from a block holding an "unstable_simulation" episode (runners/E2/e2_run.py
    cmd_desk), in any of the three conditions: the block has no figures, its episodes are listed and nothing passes."""
    logs = _speed_logs(np.random.default_rng(2))
    for lg in logs:
        lg["unstable"] = False
        if lg["block"] == "B" and lg["condition"] == "walk_0.25" and lg["seed"] == 710001:
            lg["unstable"], lg["fell"] = True, True
            lg["rpm_peak"] = np.full(12, 250.0)
    h = H.speed_reading(logs)
    b, a = h["blocks"]["B"], h["blocks"]["A"]
    assert not b["read"] and "drives" not in b and "worst_peak" not in b and b["pass_every_drive"] is None
    assert b["unstable_episodes"] == ["walk_0.25 710001"] and b["falls_in_these_episodes"] == ["walk_0.25 710001"]
    assert a["read"] and a["unstable_episodes"] == [] and a["pass_every_drive"]
    assert h["pass_every_drive_both_blocks"] is None and h["unstable_episodes"] == 1 and h["blocks_not_read"] == ["B"]
    md = H.markdown(_md_skeleton({"H2": h}))
    assert "not read" in md and "walk_0.25 710001" in md and "250.00" not in md
    for lg in logs:                                         # walking at 0.15 m/s counts too
        lg["unstable"] = lg["block"] == "A" and lg["condition"] == "walk_0.15" and lg["seed"] == 700003
    h = H.speed_reading(logs)
    assert not h["blocks"]["A"]["read"] and h["blocks"]["B"]["read"] and h["blocks_not_read"] == ["A"]


# ----------------------------------------------------------------------------------------------------------- H3
@pytest.fixture(scope="module")
def geom():
    return C.ClashGeometry()


def test_h3_on_the_records_overlap_pose_is_e1s_rule(geom):
    """100 neutral poses and the packaging record's #10 overlap (hind soles at the -18 deg inward roll, -8.49 mm):
    the clearances are ClashGeometry.batch's, the stops are evaluate_stop's and coupled_limit's."""
    pkg = json.loads(C.PACKAGING_JSON.read_text())
    row = [r for r in pkg["legs_to_each_other"]["left_hind / right_hind"]["pairs_nearer_than_10mm"]
           if {r["a"], r["b"]} == {"left_hind_sole", "right_hind_sole"}][0]
    q10 = C.deg_pose(row["at_deg"])
    logs = [{"condition": "walk_0.25", "seed": 1, "fell": False, "q": np.zeros((100, 16), dtype=np.float32)},
            {"condition": "push_right_1.0", "seed": 2, "fell": True, "q": q10[None].astype(np.float32)}]
    Q = np.vstack([lg["q"] for lg in logs]).astype(np.float64)
    B, LB = H.clash_poses(geom, Q)
    ref = geom.batch(Q)
    for k in ref:
        assert np.array_equal(B[k], ref[k]), k
    cap = C._cp().CAP_M
    for k in C.CLASH_PAIRS:                                 # a lower bound on the clearance, which B caps at 50 mm
        assert (np.minimum(LB[k], cap) <= B[k] + 1e-12).all()
    h = H.clash_reading(logs, geom=geom, progress=lambda m: None)
    a = h["all"]["#10"]
    assert abs(a["least_mm"] - row["min_mm"]) < 0.05 and a["under_0mm"] == {"count": 1, "share": 1 / 101}
    assert a["under_5mm"]["count"] == 1 and not a["at_cap"] and a["lower_bound_mm"] <= a["least_mm"]
    assert h["fallen_left_out"]["#10"]["least_mm"] == 50.0 and h["fallen_left_out"]["#10"]["at_cap"]
    assert h["all"]["#9"]["least_mm"] == 50.0 and h["samples"] == 101 and h["falls"] == 1
    stops = {s["limits_deg"]["left_hind_roll"][0]: s["id"] for s in C.candidate_stops() if s["clash"] == "10"}
    e17, e16 = h["stops"][stops[-17]], h["stops"][stops[-16]]
    want = C.evaluate_stop(geom, Q, ref, [s for s in C.candidate_stops() if s["id"] == stops[-17]][0])
    assert {k: e17[k] for k in want} == want
    assert e17["clipped"] == 1 and abs(e17["least_mm_after"] - 4.79) < 0.05 and not e17["acceptable"]
    assert e16["acceptable"] and h["stops"]["10:coupled software limit at 5 mm"]["clipped"] == 1
    assert len(h["stops"]) == 17 + 2
    assert h["by_condition"]["push_right_1.0"]["falls"] == 1
    assert h["joint_percentiles_deg"]["left_hind_roll"]["min_deg"] == pytest.approx(row["at_deg"]["left_hind_roll"],
                                                                                     abs=1e-4)


def test_h3_shares_under_5mm_use_e1s_line_and_equal_the_coupled_limits(geom):
    """Poses just either side of E1's 5 mm line on both clashes (desk geometry): the record's #9 overlap pose scaled
    by 0.83, 0.8295 and 0.825 (about 4.90, 5.14 and 7.26 mm, left side) and its #10 overlap pose with the hind rolls
    at -17 deg (the -17 deg stop applied, 4.79 mm), -16.98 deg (about 5.06 mm) and -16.9 deg (about 6.12 mm). Only
    the poses under 5 mm count, and each clash's under-5 mm count and share are its coupled limit's clipped samples;
    the poses at 5.06 and 5.14 mm make a line anywhere above about 5.06 mm count two poses, so a line other than
    E1's 5 mm shows unless it lies between about 4.90 and 5.06 mm. The fallen episode ended "unstable_simulation":
    counted as a fall and flagged, as E1 does."""
    legs = json.loads(C.PACKAGING_JSON.read_text())["legs_to_each_other"]

    def soles(pair):
        return [r for r in legs[pair]["pairs_nearer_than_10mm"] if {r["a"].split("_")[-1], r["b"].split("_")[-1]}
                == {"sole"}][0]["at_deg"]
    q9 = C.deg_pose(soles("left_fore / left_hind"))

    def hind_roll(deg):
        return C.deg_pose({**soles("left_hind / right_hind"), "left_hind_roll": deg, "right_hind_roll": deg})
    band = np.vstack([0.83 * q9, 0.8295 * q9, 0.825 * q9, hind_roll(-17.0), hind_roll(-16.98), hind_roll(-16.9)])
    ref = geom.batch(band)
    l9, l10 = C.clash_least(ref, "9"), C.clash_least(ref, "10")
    assert 0.0 < l9[0] < 0.005 < l9[1] < 0.0055 < l9[2] < 0.010 and (l9[3:] == C._cp().CAP_M).all()
    assert 0.0 < l10[3] < 0.005 < l10[4] < 0.0055 < l10[5] < 0.010 and (l10[:3] == C._cp().CAP_M).all()
    assert abs(1000 * l10[3] - 4.79) < 0.05                 # the -17 deg stop's least on the record's pose
    assert 1000 * l10[4] < 1000 * l9[1] < 5.2              # the nearest poses above the line: about 5.06 and 5.14 mm
    logs = [{"condition": "walk_0.25", "seed": 1, "fell": False, "unstable": False, "q_nonfinite_dropped": 0,
             "q": np.zeros((20, 16), dtype=np.float32)},
            {"condition": "push_left_1.0", "seed": 2, "fell": True, "unstable": True, "q_nonfinite_dropped": 3,
             "q": band.astype(np.float32)}]
    h = H.clash_reading(logs, geom=geom, progress=lambda m: None)
    n = 26
    for c in ("9", "10"):
        a = h["all"][f"#{c}"]
        assert a["under_5mm"] == {"count": 1, "share": 1 / n} and a["under_0mm"]["count"] == 0, c
        assert 0.0 < a["least_mm"] < 5.0 and not a["at_cap"]
        cl = h["stops"][f"{c}:coupled software limit at 5 mm"]
        assert cl == C.coupled_limit(geom.batch(np.vstack([lg["q"] for lg in logs]).astype(np.float64)), c)
        assert cl["clipped"] == a["under_5mm"]["count"] and cl["clipped_share"] == a["under_5mm"]["share"], c
        assert h["by_condition"]["push_left_1.0"][f"#{c}"]["under_5mm"]["count"] == 1
        assert h["by_condition"]["walk_0.25"][f"#{c}"]["under_5mm"]["count"] == 0
        assert h["fallen_left_out"][f"#{c}"]["under_5mm"]["count"] == 0
    assert h["all"]["#9 side 9L"]["under_5mm"]["count"] == 1 and h["all"]["#9 side 9R"]["under_5mm"]["count"] == 0
    assert h["unstable"] == 1 and h["unstable_episodes"] == ["push_left_1.0 2"] and h["q_nonfinite_dropped"] == 3
    assert h["falls"] == 1 and h["by_condition"]["push_left_1.0"]["unstable"] == 1
    assert h["by_condition"]["walk_0.25"]["unstable"] == 0


# ---------------------------------------------------------------------------------------------- the reference
def test_fore128_reference_is_the_stored_results():
    ref = H.fore128_reference()
    w = ref["worst_of_four"]
    assert w["H1_C1_c"] == (E3["courses"]["fore128-s3@700000"]["C1_c"], "fore128-s3 700000")
    assert w["H2_peak_rpm"][1] == "fore128-s3 A left_fore_flexion" and abs(w["H2_peak_rpm"][0] - 96.60) < 0.005
    assert w["H3_lower_bound_mm"]["#10"] == (80.74, "fore128-s3") and w["H3_least_mm"]["#9"][0] == 50.0
    assert [p for p, v in ref["policies"].items() if v["H1_met"]] == ["fore128-s0", "fore128-s1"]


# ---------------------------------------------------------------------------------------------------- end to end
def _tiny_pair(d, overrides: dict):
    """An untrained policy on the adopted model with ``overrides`` on the env config, saved as train.py saves a pair
    (``trike_checkpoints.save_pair``), with its run record."""
    import torch
    import trike_checkpoints as tc
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
    from trike_env import TrikeEnv, TrikeEnvConfig

    ec = {**TrikeEnvConfig().to_dict(), **overrides, "model_path": C.MODEL.name}
    env = TrikeEnv(TrikeEnvConfig.from_dict({**ec, "model_path": str(C.MODEL)}))
    vn = VecNormalize(DummyVecEnv([lambda: env]))
    model = PPO("MlpPolicy", vn, device="cpu", seed=0, n_steps=64, batch_size=64,
                policy_kwargs=dict(net_arch=dict(pi=[16, 16], vf=[16, 16]), activation_fn=torch.nn.ELU,
                                   log_std_init=-1.6))
    name, finite = tc.save_pair(model, vn, d / "checkpoints")
    assert finite and name == "trike60_0_steps.zip"
    (d / "run_record.json").write_text(json.dumps({"settings": {"env_config": ec, "net": [16, 16],
                                                                "log_std_init": -1.6, "seed": 0}}))
    return d


@pytest.fixture(scope="module")
def tiny_policy(tmp_path_factory):
    """On the robot's own sensors (57 inputs): the own-sensors run's observation."""
    return _tiny_pair(tmp_path_factory.mktemp("tiny"), {"obs_foot_loads": False, "obs_ankle_angles": False,
                                                       "obs_privileged_lin_vel": False})


@pytest.fixture
def cached_thermal_fits(monkeypatch):
    """The thermal model's fit (``DriveThermal.calibrate``, a 200-step bisection that dominates a demo course's
    time) done once per drive type and time constant: the fit does not read the drive's name, so every node is the
    same one rebuilt on its own drive and room."""
    from dataclasses import replace

    from telemetry.thermal import DriveThermal, ThermalNode

    real, cache = DriveThermal.calibrate, {}

    def calibrate(self, time_constant_s, room_c=None):
        key = (replace(self, name=""), float(time_constant_s))
        if key not in cache:
            cache[key] = real(self, time_constant_s)
        n = cache[key]
        return ThermalNode(self, n.r_th_k_per_w, n.c_j_per_k, room_c=room_c)

    monkeypatch.setattr(DriveThermal, "calibrate", calibrate)


def test_end_to_end_on_a_tiny_policy(tiny_policy, monkeypatch, tmp_path, cached_thermal_fits):
    """The CLI on a 57-input policy, with episodes and demo segments shortened to 2.1 s and one seed per block: the
    outputs, the provenance and the labels (the demo modelled for 2 min, not one pack). Figures are not checked (an
    untrained policy)."""
    monkeypatch.setattr(H, "run_episodes", functools.partial(H.run_episodes, seconds=2.1,
                                                             blocks={"A": (700000,), "B": (710000,)}))
    monkeypatch.setattr(H, "run_courses", functools.partial(H.run_courses, segment_s=2.1, minutes=2.0))
    out = tmp_path / "out"
    assert H.main(["--ckpt-dir", str(tiny_policy / "checkpoints"), "--out", str(out), "--label", "tiny"]) == 0
    res = json.loads((out / "hardware_readings.json").read_text())
    zp = tiny_policy / "checkpoints" / "trike60_0_steps.zip"
    pk = tiny_policy / "checkpoints" / "trike60_vecnormalize_0_steps.pkl"
    assert res["policy"]["zip_sha256"] == C.sha256_file(zp) and res["policy"]["vecnormalize_sha256"] == C.sha256_file(pk)
    assert res["policy"]["inputs"] == 57 and res["model"]["sha256"] == C.sha256_file(C.MODEL)
    assert res["tool_sha256"] == C.sha256_file(H.HERE) and res["candidate_checks_sha256"][:16] == H.FROZEN_SHA16
    assert res["provenance"]["sha256"]["sim/candidate_checks.py"][:16] == H.FROZEN_SHA16
    assert set(res["readings"]) == {"H1", "H2", "H3"} and len(res["episodes"]) == 14
    assert set(res["readings"]["H2"]["blocks"]) == {"A", "B"} and res["readings"]["H3"]["episodes"] == 14
    assert set(res["readings"]["H1"]["courses"]) == {"700000", "710000"}
    assert (out / "demo_course_seed700000.json").exists() and (out / "demo_course_seed710000.json").exists()
    for k in ("H1", "H2", "H3"):
        assert ("SIMULATION" in res["readings"][k]["evidence"]) and ("DESK" in res["readings"][k]["evidence"])
    md = (out / "hardware_readings.md").read_text()
    assert "**SIMULATION** and **DESK**" in md and "not verdicts" in md
    assert md.count("## H") == 3 and "DESK on SIMULATED torques" in md and "SIMULATION logs, DESK geometry" in md
    # the env and the versions that built the policy; the state read at the start, and unchanged at the end
    import stable_baselines3
    import torch
    pv = res["provenance"]
    assert pv["torch"] == torch.__version__ and pv["stable_baselines3"] == stable_baselines3.__version__
    env = pv["environment"]
    assert env["trike_env_path"] == "hardware/triceratops_build/rl/trike_env.py" and not env["from_TRIKE_ENV_DIR"]
    assert env["trike_env_sha256"] == env["tree_trike_env_sha256"] == C.sha256_file(RL_DIR / "trike_env.py")
    assert res["modules_loaded"]["trike_env"]["sha256"] == env["trike_env_sha256"]
    assert res["state_at_end"] == {"same_as_at_start": True, "changes": []} and "changed during the run" not in md
    assert all(r["delay_steps_used"] == [10, 10, 10] for r in res["readings"]["H1"]["courses"].values())
    assert all(e["delay_steps"] == 10 for e in res["episodes"])
    # only H2 needs only the three speed conditions; a tree that changes during the run is flagged
    states = iter([{"build_tree_clean": True, "changed_paths": []},
                   {"build_tree_clean": False, "changed_paths": [" M rl/trike_env.py"]}])
    monkeypatch.setattr(H, "git_state", lambda: next(states))
    out2 = tmp_path / "h2"
    assert H.main(["--zip", str(zp), "--vecnormalize", str(pk), "--run-record", str(tiny_policy / "run_record.json"),
                   "--out", str(out2), "--readings", "h2"]) == 0
    r2 = json.loads((out2 / "hardware_readings.json").read_text())
    assert set(r2["readings"]) == {"H2"} and {e["condition"] for e in r2["episodes"]} == set(H.SPEED_CONDITIONS)
    assert r2["git"] == {"build_tree_clean": True, "changed_paths": []}
    assert not r2["state_at_end"]["same_as_at_start"] and r2["state_at_end"]["changes"][0].startswith("build tree")
    assert "changed during the run" in (out2 / "hardware_readings.md").read_text()


def test_the_env_named_by_trike_env_dir_is_the_one_read(tiny_policy, tmp_path, monkeypatch):
    """A fresh process with TRIKE_ENV_DIR naming a folder that holds a marked copy of rl/trike_env.py and a
    demo_course.py that fails on import (an export of rl/ alone: no sim/): on the --zip command line the episodes and
    the demo course run on that env copy, with the tree's measuring code and model, and the provenance names each
    file. In this process trike_env is already the tree's, so naming another folder is refused before anything runs."""
    export = tmp_path / "export_rl"
    export.mkdir()
    copy_env = export / "trike_env.py"
    copy_env.write_text((RL_DIR / "trike_env.py").read_text() + "\n_EXPORT_MARKER = 'hardware_readings test'\n")
    (export / "demo_course.py").write_text("raise ImportError('the export\\'s demo_course must not be used')\n")
    zp = tiny_policy / "checkpoints" / "trike60_0_steps.zip"
    pk = tiny_policy / "checkpoints" / "trike60_vecnormalize_0_steps.pkl"
    out = tmp_path / "out"
    script = f"""
import functools, json, sys
from dataclasses import replace
sys.path.insert(0, {str(RL_DIR / "analysis")!r})
import hardware_readings as H
H.run_episodes = functools.partial(H.run_episodes, seconds=2.1, blocks={{"A": (700000,), "B": (710000,)}})
H.run_courses = functools.partial(H.run_courses, seeds=(700000,), segment_s=2.1, minutes=2.0)
from telemetry.thermal import DriveThermal, ThermalNode
real, cache = DriveThermal.calibrate, {{}}
def calibrate(self, time_constant_s, room_c=None):
    key = (replace(self, name=""), float(time_constant_s))
    if key not in cache:
        cache[key] = real(self, time_constant_s)
    return ThermalNode(self, cache[key].r_th_k_per_w, cache[key].c_j_per_k, room_c=room_c)
DriveThermal.calibrate = calibrate
rc = H.main(["--zip", {str(zp)!r}, "--vecnormalize", {str(pk)!r}, "--run-record",
             {str(tiny_policy / "run_record.json")!r}, "--out", {str(out)!r}, "--readings", "H1,H2"])
te = sys.modules["trike_env"]
print("RESULT " + json.dumps({{"rc": rc, "file": te.__file__, "marker": getattr(te, "_EXPORT_MARKER", None)}}))
"""
    envv = {**os.environ, "TRIKE_ENV_DIR": str(export)}
    pr = subprocess.run([sys.executable, "-c", script], cwd=tmp_path, env=envv, capture_output=True, text=True,
                        timeout=600)
    assert pr.returncode == 0, pr.stderr[-3000:]
    got = json.loads([ln for ln in pr.stdout.splitlines() if ln.startswith("RESULT ")][-1][7:])
    assert got["rc"] == 0 and got["marker"] == "hardware_readings test"
    assert os.path.realpath(got["file"]) == os.path.realpath(copy_env)
    res = json.loads((out / "hardware_readings.json").read_text())
    env = res["provenance"]["environment"]
    assert env["from_TRIKE_ENV_DIR"] and env["TRIKE_ENV_DIR"] == str(export)
    assert os.path.realpath(env["trike_env_path"]) == os.path.realpath(copy_env)
    assert env["trike_env_sha256"] == C.sha256_file(copy_env) != env["tree_trike_env_sha256"]
    assert res["modules_loaded"]["trike_env"]["sha256"] == C.sha256_file(copy_env)
    for name in H.MEASURING_MODULES:                         # the measuring code stays the tree's
        assert res["modules_loaded"][name]["path"].startswith("hardware/triceratops_build/rl/"), name
    assert set(res["readings"]) == {"H1", "H2"} and res["readings"]["H1"]["courses"]["700000"]["delay_steps_used"]
    assert "TRIKE_ENV_DIR" in (out / "hardware_readings.md").read_text()
    monkeypatch.setenv("TRIKE_ENV_DIR", str(export))
    with pytest.raises(H.Refusal, match="trike_env was loaded from"):
        H.env_module()


TRAP = "raise ImportError('the export\\'s {} must not be imported: only the env comes from it')\n"


def _trapped_export(root):
    """An export of rl/ whose env is a marked copy of rl/trike_env.py and whose measuring code (the demo course, the
    thermal, power and load models, the gait report helpers, gait_metrics) fails on import; a harmless steer_eval.py
    beside them, which the tool never imports."""
    export = root / "export_rl"
    (export / "telemetry").mkdir(parents=True)
    (export / "analytics").mkdir()
    (export / "trike_env.py").write_text((RL_DIR / "trike_env.py").read_text()
                                         + "\n_EXPORT_MARKER = 'hardware_readings test'\n")
    for rel in ("demo_course.py", "gait_metrics.py", "telemetry/__init__.py", "telemetry/thermal.py",
                "telemetry/power.py", "telemetry/loads.py", "analytics/gait_report.py", "analytics/gait_core.py"):
        (export / rel).write_text(TRAP.format(rel))
    (export / "steer_eval.py").write_text("HARMLESS = True\n")
    return export


def test_trike_env_dir_on_the_ckpt_dir_command_line(tiny_policy, tmp_path):
    """A fresh process with TRIKE_ENV_DIR naming an export whose measuring code fails on import, on the --ckpt-dir
    command line: main() finds the pair through the sweep's loaders (which put the export first on sys.path) before the
    readings start, yet the episodes and the demo course run on the export's env with the tree's demo course, gait
    report helpers and thermal model, and the outputs say so. Nothing is imported before main() but this tool (the
    thermal fit is cached from inside the courses). Then the same process state with a module from the export loaded
    beside the env (steer_eval) is refused before anything runs, with nothing written."""
    export = _trapped_export(tmp_path)
    out = tmp_path / "out"
    script = f"""
import importlib, json, sys
from dataclasses import replace
sys.path.insert(0, {str(RL_DIR / "analysis")!r})
import hardware_readings as H
run_episodes, run_courses = H.run_episodes, H.run_courses
H.run_episodes = lambda b, conds, **kw: run_episodes(b, conds, seconds=2.1, blocks={{"A": (700000,)}}, **kw)
def courses(b, **kw):
    TH = importlib.import_module("telemetry.thermal")   # whichever copy the readings use, imported by now
    real, cache = TH.DriveThermal.calibrate, {{}}
    def calibrate(self, time_constant_s, room_c=None):
        key = (replace(self, name=""), float(time_constant_s))
        if key not in cache:
            cache[key] = real(self, time_constant_s)
        return TH.ThermalNode(self, cache[key].r_th_k_per_w, cache[key].c_j_per_k, room_c=room_c)
    TH.DriveThermal.calibrate = calibrate
    return run_courses(b, seeds=(700000,), segment_s=2.1, minutes=2.0, **kw)
H.run_courses = courses
rc = H.main(["--ckpt-dir", {str(tiny_policy / "checkpoints")!r}, "--out", {str(out)!r}, "--readings", "H1,H2"])
files = {{n: getattr(sys.modules.get(n), "__file__", None) for n in H.LOADED_MODULES}}
marker = getattr(sys.modules["trike_env"], "_EXPORT_MARKER", None)
import steer_eval                                        # the export's, now first on sys.path
rc2 = H.main(["--ckpt-dir", {str(tiny_policy / "checkpoints")!r}, "--out", {str(tmp_path / "out2")!r}, "--readings", "H2"])
print("RESULT " + json.dumps({{"rc": rc, "rc2": rc2, "files": files, "marker": marker,
                               "steer_eval": steer_eval.__file__}}))
"""
    envv = {**os.environ, "TRIKE_ENV_DIR": str(export)}
    pr = subprocess.run([sys.executable, "-c", script], cwd=tmp_path, env=envv, capture_output=True, text=True,
                        timeout=600)
    assert pr.returncode == 0, pr.stderr[-3000:]
    got = json.loads([ln for ln in pr.stdout.splitlines() if ln.startswith("RESULT ")][-1][7:])
    assert got["rc"] == 0 and got["marker"] == "hardware_readings test"
    assert os.path.realpath(got["files"]["trike_env"]) == os.path.realpath(export / "trike_env.py")
    build = os.path.realpath(RL_DIR.parent)
    for name in ("demo_course", "gait_report", "gait_core", "telemetry.thermal", "telemetry.power", "telemetry.loads",
                 "gait_pipe1", "sweep", "candidate_checks"):
        assert got["files"][name] and os.path.realpath(got["files"][name]).startswith(build + os.sep), name
    res = json.loads((out / "hardware_readings.json").read_text())
    assert res["provenance"]["environment"]["from_TRIKE_ENV_DIR"] and res["measuring_code_check"]["not_from_tree"] == []
    assert os.path.realpath(res["provenance"]["environment"]["trike_env_path"]) == os.path.realpath(
        export / "trike_env.py")
    for name, v in res["modules_loaded"].items():
        if name != "trike_env" and not name.startswith("environments."):
            assert v["path"].startswith("hardware/triceratops_build/"), (name, v["path"])
    assert set(res["readings"]) == {"H1", "H2"} and res["readings"]["H1"]["courses"]["700000"]["delay_steps_used"]
    # the second run: a module from the export beside the env is refused before anything runs, nothing written
    assert got["rc2"] == 2 and os.path.realpath(got["steer_eval"]) == os.path.realpath(export / "steer_eval.py")
    assert "REFUSED: before these episodes or courses ran" in pr.stderr and "steer_eval" in pr.stderr
    assert not (tmp_path / "out2" / "hardware_readings.json").exists()


def test_measuring_code_from_outside_the_tree_is_refused(tiny_policy, tmp_path, monkeypatch, capsys):
    """modules_not_from_tree names a measuring module loaded from outside the build tree or from the TRIKE_ENV_DIR
    folder, and any module from that folder but trike_env; a module loaded that way while the courses run makes the
    tool refuse after them, with nothing written (exit 2)."""
    import types
    assert H.modules_not_from_tree() == []
    fake = types.ModuleType("gait_core")
    fake.__file__ = str(tmp_path / "elsewhere" / "gait_core.py")
    monkeypatch.setitem(sys.modules, "gait_core", fake)
    assert H.modules_not_from_tree() == [f"gait_core ({os.path.realpath(fake.__file__)})"]
    with pytest.raises(H.Refusal, match="gait_core"):
        H.check_measuring_code("here")
    monkeypatch.delitem(sys.modules, "gait_core")
    other = types.ModuleType("export_helper")             # not a named module, but from the TRIKE_ENV_DIR folder
    other.__file__ = str(tmp_path / "export_rl" / "export_helper.py")
    monkeypatch.setitem(sys.modules, "export_helper", other)
    assert H.modules_not_from_tree() == []                 # TRIKE_ENV_DIR unset: no export to come from
    monkeypatch.setenv("TRIKE_ENV_DIR", str(tmp_path / "export_rl"))
    assert H.modules_not_from_tree() == [f"export_helper ({os.path.realpath(other.__file__)})"]
    monkeypatch.delenv("TRIKE_ENV_DIR")
    monkeypatch.delitem(sys.modules, "export_helper")
    stored = json.loads((DEMO / "fore128-s0" / "demo_course.json").read_text())

    def courses(bundle, **kw):                              # the courses "ran" and loaded a gait_core from elsewhere
        sys.modules["gait_core"] = fake
        return {700000: stored, 710000: stored}
    monkeypatch.setattr(H, "run_courses", courses)
    out = tmp_path / "out"
    assert H.main(["--ckpt-dir", str(tiny_policy / "checkpoints"), "--out", str(out), "--readings", "H1"]) == 2
    err = capsys.readouterr().err
    assert "REFUSED: after the demo courses ran and H1 was read" in err and "gait_core" in err
    assert "No readings were written" in err
    assert not (out / "hardware_readings.json").exists() and not list(out.glob("demo_course_seed*.json"))


def test_a_steering_policy_walks_the_straight_episodes_and_a_course(tmp_path, cached_thermal_fits):
    """The steering dev runs' preset (heading and speed commands, the heat-peak cost, whole-robot draws): given a
    speed alone, the steering env holds the reset heading, so E1's episodes and E3's course run unchanged."""
    d = _tiny_pair(tmp_path, json.loads((RL_DIR / "configs" / "steer1_dev_heat1.json").read_text()))
    b = H.load_bundle(d / "checkpoints" / "trike60_0_steps.zip", d / "checkpoints" / "trike60_vecnormalize_0_steps.pkl")
    assert b["env_config"]["command_mode"] == "heading_and_speed"
    logs = H.run_episodes(b, ("walk_0.25", "stand"), blocks={"A": (700000,)}, seconds=2.1, progress=lambda m: None)
    assert [lg["delay_steps"] for lg in logs] == [10, 10] and not any(lg["unstable"] for lg in logs)
    assert set(H.speed_reading(logs)["blocks"]) == {"A"}
    import demo_course
    courses = H.run_courses(b, seeds=(700000,), segment_s=2.1, minutes=2.0, progress=lambda m: None)
    d = courses[700000]
    assert d["loop"] == [list(x) for x in H.LOOP] and d["_delay_steps_used"] == [10, 10, 10]
    assert d["_physics_dt_s"] == [0.001]
    h = H.heat_reading(courses)
    assert set(h["courses"]) == {"700000"} and h["courses"]["700000"]["delay_steps_used"] == [10, 10, 10]
    assert h["loop"]["walk_command_mps"] == demo_course.SEGMENTS[d["loop"][0][0]] == 0.25
