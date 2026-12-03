"""The 'sound but tight' reading tool (``rl/analysis/stance_sound_but_tight.py``). Its comparison helpers (``_same`` with NaN, tuples and bools; ``_diff_paths``), its per-heading statistics of the
three tight bars (``_tight_stats``: NaN counting, both directions, a value on its bar), and the reading, the
reproduction check, the NaN note and the exit codes, run end to end through ``main()`` with a stand-in for main's gate
code (``_import_repo`` replaced by a small fake that applies each declared bar and skips a bar that is None, as main's
``classify_stance_episode`` does); each no-reading case (exit 3) the step sheet's 2.7 lists has its own test. One test runs main's own
gate code from this checkout (skipped only when it does not import): every name the tool imports exists, and setting
the three tight bars to None removes exactly those bars. Whole certificates are read by the validation runs the step
sheet records (runs/trike60-main-stance-r2_STEPS.md, 2.7). Report only; nothing trains. Run by hand:
    python -m pytest hardware/triceratops_build/rl/tests/test_stance_sound_but_tight.py
"""

from __future__ import annotations

import csv
import dataclasses
import json
import math
import sys
from types import SimpleNamespace

import pytest

from conftest import RL_DIR

sys.path.insert(0, str(RL_DIR / "analysis"))
import stance_sound_but_tight as sbt  # noqa: E402

NAN = math.nan
INF = math.inf


# ----- _same ----------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "a,b,same",
    [
        (NAN, NAN, True),
        (NAN, 1.0, False),
        (1.0, NAN, False),
        (1, NAN, False),
        (INF, INF, True),
        (INF, -INF, False),
        (1, 1.0, True),  # a JSON round trip may turn a whole float into an int
        (0.1 + 0.2, 0.3, False),  # exact, no tolerance
        ((1, 2.0, NAN), [1, 2.0, NAN], True),  # a tuple from as_dict() against a JSON list
        ((1, 2), [1, 2, 3], False),
        ([NAN], [0.0], False),
        (True, True, True),
        (False, False, True),
        (True, False, False),
        (True, 1, False),  # a bool is never a number here
        (1, True, False),
        (0, False, False),
        (None, None, True),
        (None, "None", False),
        ("a", "a", True),
        ({"x": NAN, "y": [1, (2, NAN)]}, {"x": NAN, "y": [1, [2, NAN]]}, True),
        ({"x": 1}, {"x": 1, "y": 2}, False),
        ({"x": 1}, {"y": 1}, False),
        ({"x": True}, {"x": 1}, False),
    ],
)
def test_same(a, b, same):
    assert sbt._same(a, b) is same
    assert sbt._same(b, a) is same


# ----- _diff_paths ----------------------------------------------------------------------------------------------------


def test_diff_paths_is_empty_for_equal_values_nan_included():
    assert sbt._diff_paths({"a": [1, NAN, (2, 3)], "b": {"c": NAN}}, {"a": [1, NAN, [2, 3]], "b": {"c": NAN}}) == []


def test_diff_paths_names_each_differing_leaf_and_each_one_sided_key():
    rederived = {"passed": False, "per_heading": [{"n_clean": 0}, {"n_clean": 3}], "only_here": 1}
    recorded = {"passed": False, "per_heading": [{"n_clean": 0}, {"n_clean": 2}], "only_there": 2}
    assert sbt._diff_paths(rederived, recorded, "result") == [
        "result.only_here: only in re-derived",
        "result.only_there: only in recorded",
        "result.per_heading[1].n_clean: re-derived 3, recorded 2",
    ]


def test_diff_paths_reports_a_length_change_once_at_the_list():
    assert sbt._diff_paths({"x": [1, 2]}, {"x": [1, 2, 3]}) == [".x: re-derived [1, 2], recorded [1, 2, 3]"]


def test_diff_paths_reports_a_bool_against_an_int_and_nan_against_a_number():
    assert sbt._diff_paths([True, NAN], [1, 0.5], "r") == [
        "r[0]: re-derived True, recorded 1",
        "r[1]: re-derived nan, recorded 0.5",
    ]


# ----- _tight_stats ---------------------------------------------------------------------------------------------------


def test_tight_stats_ceiling_counts_an_unmeasured_value_as_failing_and_leaves_it_out_of_median_and_worst():
    s = sbt._tight_stats([0.0005, 0.001, NAN, 0.0008], "max", 0.0008)
    assert s == {
        "bar": 0.0008,
        "direction": "max",
        "median": 0.0008,  # of the three measured values
        "worst": 0.001,
        "n_fail": 2,  # 0.001 over the bar, and the NaN; 0.0008 is on the bar and passes (strict comparison)
        "n_unmeasured": 1,
        "n": 4,
    }


def test_tight_stats_floor_takes_the_smallest_as_worst():
    s = sbt._tight_stats([0.25, 0.16, 0.17, 0.2], "min", 0.17)
    assert (s["worst"], s["median"], s["n_fail"], s["n_unmeasured"], s["n"]) == (0.16, 0.185, 1, 0, 4)


def test_tight_stats_infinities_are_unmeasured_in_both_directions():
    ceiling = sbt._tight_stats([INF, 0.5], "max", 1.23)
    floor = sbt._tight_stats([-INF, 0.2], "min", 0.17)
    assert (ceiling["worst"], ceiling["n_fail"], ceiling["n_unmeasured"]) == (0.5, 1, 1)
    assert (floor["worst"], floor["n_fail"], floor["n_unmeasured"]) == (0.2, 1, 1)


def test_tight_stats_with_nothing_measured():
    s = sbt._tight_stats([NAN, NAN], "max", 1.23)
    assert math.isnan(s["median"]) and math.isnan(s["worst"])
    assert (s["n_fail"], s["n_unmeasured"], s["n"]) == (2, 2, 2)


# ----- the reading, end to end through main(), on a stand-in for main's gate code ----------------------------------

GRID = (-90.0, -45.0, 0.0, 45.0, 90.0, 180.0)
SEEDS = list(range(3042, 3047))  # five seeds keep the fake small; the fake's bound is the clean share
KIND = "stance_quality_heading/v1"
CRITERIA = (  # (key, metric, direction), as main's EPISODE_CRITERIA lists them
    ("min_all_feet_support", "all_feet_support", "min"),
    ("max_window_displacement_m", "window_displacement_m", "max"),
    ("min_foot_load_share", "min_foot_load_share", "min"),
    ("max_settle_peak_floor_force_bw", "settle_peak_floor_force_bw", "max"),
)
STILL = {"all_feet_support": 1.0, "window_displacement_m": 0.0002, "min_foot_load_share": 0.215,
         "settle_peak_floor_force_bw": 1.07, "length": 1000}  # fmt: skip
TOML = f"""[env]
max_episode_steps = 1000
timestep = 0.001
frame_skip = 20

[curriculum]
gate_kind = "{KIND}"
min_all_feet_support = 0.98
max_window_displacement_m = 0.0008
min_foot_load_share = 0.17
max_settle_peak_floor_force_bw = 1.23
"""


@dataclasses.dataclass(frozen=True)
class FakeThresholds:
    min_all_feet_support: float | None
    max_window_displacement_m: float | None
    min_foot_load_share: float | None
    max_settle_peak_floor_force_bw: float | None
    min_avg_reward: float = 900.0
    min_full_horizon_fraction: float = 0.95
    min_clean_stance_lcb: float = 0.8
    min_eval_episodes: int = 5

    @classmethod
    def from_curriculum(cls, curriculum):
        return cls(**{key: curriculum[key] for key, _, _ in CRITERIA})

    def declares_statue_criteria(self):
        return False


class FakeResult:
    def __init__(self, per_heading, n_clean_seeds):
        self.per_heading = per_heading
        self.n_seeds = len(SEEDS)
        self.n_clean_seeds = n_clean_seeds
        self.clean_seed_lcb = n_clean_seeds / len(SEEDS)
        failures = [f"heading {yaw:+g}: clean" for yaw, h in per_heading if not h.passed]
        if self.clean_seed_lcb < 0.8:
            failures.insert(0, f"clean_seed_lcb {self.clean_seed_lcb:.4f} < 0.8000")
        self.failures = tuple(failures)
        self.passed = not failures

    def as_dict(self):
        return {"passed": self.passed, "n_clean_seeds": self.n_clean_seeds, "clean_seed_lcb": self.clean_seed_lcb,
                "per_heading": [{"yaw_deg": yaw, "n_clean": h.n_clean} for yaw, h in self.per_heading]}  # fmt: skip


def _reasons(metrics, th, horizon):
    out = [] if metrics.length >= horizon else ["horizon: ended early"]
    for key, metric, direction in CRITERIA:
        bar = getattr(th, key)
        if bar is None:  # an undeclared bar is skipped, as main's classify_stance_episode does
            continue
        value = getattr(metrics, metric)
        if not math.isfinite(value) or (value > bar if direction == "max" else value < bar):
            out.append(f"{key}: {value!r} against {bar!r}")
    return tuple(out)


def fake_evaluate(policy, th, *, horizon, seeds, statue_by_heading, control_dt):
    per_heading, dirty = [], set()
    for yaw in GRID:
        by_seed = {ep.seed: ep for ep in policy if ep.yaw_deg == yaw}
        reasons = tuple(_reasons(by_seed[seed].metrics, th, horizon) for seed in seeds)
        dirty |= {seed for seed, r in zip(seeds, reasons) if r}
        n_clean = sum(1 for r in reasons if not r)
        counts = {key: sum(1 for r in reasons if any(x.startswith(key + ":") for x in r)) for key, _, _ in CRITERIA}
        per_heading.append((yaw, SimpleNamespace(
            episode_reasons=reasons, n_clean=n_clean, n_episodes=len(seeds), clean_lcb=n_clean / len(seeds),
            passed=n_clean / len(seeds) >= 0.8, failures=() if n_clean / len(seeds) >= 0.8 else ("clean",),
            mean_reward=1499.9, full_horizon_fraction=1.0, criterion_failures=counts)))  # fmt: skip
    return FakeResult(per_heading, len(seeds) - len(dirty))


def write_certificate(tmp_path, metrics_of, *, flip=None, gate_sha="sha256:bars", with_json=True):
    """A fake certificate directory: the CSV (role, reasons), a stage TOML, and the fake repository dict."""
    th = FakeThresholds.from_curriculum({key: bar for key, bar in
                                         (("min_all_feet_support", 0.98), ("max_window_displacement_m", 0.0008),
                                          ("min_foot_load_share", 0.17), ("max_settle_peak_floor_force_bw", 1.23))})  # fmt: skip
    policy = [SimpleNamespace(seed=seed, yaw_deg=yaw, metrics=SimpleNamespace(**metrics_of(seed, yaw)))
              for seed in SEEDS for yaw in GRID]  # fmt: skip
    reasons = [_reasons(ep.metrics, th, 1000) for ep in policy]
    clean = [not r for r in reasons]
    if flip is not None:
        clean[flip] = not clean[flip]
    cert = tmp_path / "01_stance"
    cert.mkdir()
    with (cert / sbt.CSV_NAME).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["role", "yaw_deg", "panel_seed", "reasons"])
        for ep, r in zip(policy, reasons):
            writer.writerow(["policy", ep.yaw_deg, ep.seed, "; ".join(r)])
    if with_json:
        result = fake_evaluate(policy, th, horizon=1000, seeds=SEEDS, statue_by_heading=None, control_dt=0.02)
        report = {"passed": result.passed, "failures": list(result.failures), "result": result.as_dict(),
                  "gate_sha256": gate_sha, "task_sha256": "sha256:task",
                  "handoff": {"checkpoint_sha256": "sha256:checkpoint", "normalization_sha256": "sha256:norm"}}  # fmt: skip
        (cert / sbt.JSON_NAME).write_text(json.dumps(report), encoding="utf-8")
    toml = tmp_path / "stance.toml"
    toml.write_text(TOML, encoding="utf-8")
    evidence = SimpleNamespace(
        gate_sha256=gate_sha, horizon=1000, control_dt=0.02, protocol="whole_scene_yaw/v1", heading_grid_deg=GRID,
        policy_deterministic=True, seed_start=SEEDS[0], n_seeds=len(SEEDS), policy=policy, policy_clean=clean,
        policy_reached_horizon=[ep.metrics.length >= 1000 for ep in policy], absent_metrics=(), statue=[],
        statue_by_heading={}, task_sha256="sha256:task", checkpoint_sha256="sha256:checkpoint",
        normalization_sha256="sha256:norm")  # fmt: skip
    g = {
        "PUBLICATION_SEED_START": 3042,
        "gate_config_sha256": lambda view: "sha256:bars",
        "gate_config_view": lambda curriculum: curriculum,
        "EPISODE_CRITERIA": CRITERIA,
        "StanceV2Thresholds": FakeThresholds,
        "reason_key": lambda reason: reason.split(":", 1)[0],
        "unrecorded_criteria": lambda thresholds, fields: [],
        "HEADING_GRID_DEG": GRID,
        "HEADING_PROTOCOL": "whole_scene_yaw/v1",
        "KIND": KIND,
        "evaluate": fake_evaluate,
        "grid_refusals": lambda policy, seeds, grid: [],
        "read_panel": lambda path: evidence,
        "statue_references": None,
        "STANCE_METRIC_FIELDS": tuple(metric for _, metric, _ in CRITERIA) + ("length",),
    }
    return cert, toml, g


def run_main(monkeypatch, capsys, tmp_path, cert, toml, g):
    monkeypatch.setattr(sbt, "_import_repo", lambda repo: g)
    out = tmp_path / "summary.json"
    monkeypatch.setattr(
        sys, "argv", ["sbt", "--repo", str(tmp_path), str(cert), "--toml", str(toml), "--out", str(out)]
    )
    code = sbt.main()
    return code, capsys.readouterr().out, json.loads(out.read_text(encoding="utf-8"))


def test_a_still_policy_reads_pass_and_exits_0(monkeypatch, capsys, tmp_path):
    cert, toml, g = write_certificate(tmp_path, lambda seed, yaw: STILL)
    code, text, summary = run_main(monkeypatch, capsys, tmp_path, cert, toml, g)
    assert (code, summary["reading"], summary["reproduction"]["reproduced"]) == (0, "PASS", True)
    assert summary["reproduction"]["json_result_differences"] == []  # the JSON beside the CSV was found and compared
    assert text.splitlines()[-1] == "READING: PASS"


def test_a_policy_failing_only_the_three_tight_bars_reads_sound_but_tight_and_exits_0(monkeypatch, capsys, tmp_path):
    tight = {**STILL, "window_displacement_m": 0.012, "settle_peak_floor_force_bw": 2.0, "min_foot_load_share": 0.16}
    cert, toml, g = write_certificate(tmp_path, lambda seed, yaw: tight)
    code, text, summary = run_main(monkeypatch, capsys, tmp_path, cert, toml, g)
    assert (code, summary["reading"]) == (0, "SOUND BUT TIGHT")
    assert (summary["all_bars"]["passed"], summary["tight_set_aside"]["passed"]) == (False, True)
    assert summary["reproduction"]["json_result_differences"] == []  # the report's result block reproduced
    stats = summary["headings"][0]["tight_bar_values"]["max_window_displacement_m"]
    assert (stats["median"], stats["worst"], stats["n_fail"]) == (0.012, 0.012, len(SEEDS))  # how far over: reported
    assert all(h["episodes_failing_only_tight_bars"] == len(SEEDS) for h in summary["headings"])
    assert text.splitlines()[-1] == "READING: SOUND BUT TIGHT"


def test_a_stepping_policy_reads_not_sound_and_exits_1(monkeypatch, capsys, tmp_path):
    stepping = {**STILL, "all_feet_support": 0.3, "window_displacement_m": 0.06}
    cert, toml, g = write_certificate(tmp_path, lambda seed, yaw: stepping)
    code, text, summary = run_main(monkeypatch, capsys, tmp_path, cert, toml, g)
    assert (code, summary["reading"]) == (1, "NOT SOUND")
    assert summary["headings"][0]["criterion_failures_tight_set_aside"]["min_all_feet_support"] == len(SEEDS)
    assert "still failing with the tight three set aside: clean_seed_lcb" in text
    assert text.splitlines()[-1] == "READING: NOT SOUND"


def test_an_unmeasured_tight_cell_is_not_applied_when_set_aside_and_the_tool_says_so(monkeypatch, capsys, tmp_path):
    def metrics(seed, yaw):
        return {**STILL, "settle_peak_floor_force_bw": NAN} if seed in (3042, 3043) and yaw == 0.0 else STILL

    cert, toml, g = write_certificate(tmp_path, metrics)
    code, text, summary = run_main(monkeypatch, capsys, tmp_path, cert, toml, g)
    # every bar: each NaN fails as unmeasured (3 of 5 clean at 0 degrees, below the fake's 0.8); set aside: the bar is
    # not applied, so both episodes are clean and the reading turns on two cells nothing measured
    assert summary["tight_metric_unmeasured_cells"] == 2
    assert summary["headings"][2]["all_bars"]["n_clean"] == len(SEEDS) - 2
    assert summary["headings"][2]["tight_set_aside"]["n_clean"] == len(SEEDS)
    stats = summary["headings"][2]["tight_bar_values"]["max_settle_peak_floor_force_bw"]
    assert (stats["n_unmeasured"], stats["n_fail"], stats["worst"]) == (2, 2, 1.07)
    assert "NOTE: 2 (episode, tight bar) cells are unmeasured" in text
    assert code == 0 and summary["reading"] == "SOUND BUT TIGHT"


def test_a_flipped_clean_flag_is_not_reproduced_and_exits_3(monkeypatch, capsys, tmp_path):
    tight = {**STILL, "window_displacement_m": 0.012}
    cert, toml, g = write_certificate(tmp_path, lambda seed, yaw: tight, flip=7)
    code, text, summary = run_main(monkeypatch, capsys, tmp_path, cert, toml, g)
    assert code == 3 and summary["reproduction"]["clean_flag_mismatches"] == 1
    assert text.splitlines()[-1] == "READING: SOUND BUT TIGHT  (NOT VALID: (a) did not reproduce)"


def test_other_bars_than_the_ones_scored_are_not_reproduced_and_exit_3(monkeypatch, capsys, tmp_path):
    cert, toml, g = write_certificate(tmp_path, lambda seed, yaw: STILL, gate_sha="sha256:other")
    code, text, summary = run_main(monkeypatch, capsys, tmp_path, cert, toml, g)
    assert code == 3 and summary["reading"] == "PASS"
    assert summary["reproduction"]["binding_problems"][0].startswith(
        "gate_sha256: CSV sha256:other vs TOML sha256:bars"
    )
    assert "(NOT VALID: (a) did not reproduce)" in text


def test_a_recorded_verdict_that_differs_from_the_rederived_one_exits_3(monkeypatch, capsys, tmp_path):
    cert, toml, g = write_certificate(tmp_path, lambda seed, yaw: STILL)
    report = json.loads((cert / sbt.JSON_NAME).read_text(encoding="utf-8"))
    report["result"]["n_clean_seeds"] = 4
    (cert / sbt.JSON_NAME).write_text(json.dumps(report), encoding="utf-8")
    code, _, summary = run_main(monkeypatch, capsys, tmp_path, cert, toml, g)
    assert code == 3
    assert summary["reproduction"]["json_result_differences"] == ["result.n_clean_seeds: re-derived 5, recorded 4"]


# ----- no reading: every path that stops (a) exits 3 ------------------------------------------------------------------


def run_main_no_summary(monkeypatch, capsys, tmp_path, cert, toml, g, *extra):
    monkeypatch.setattr(sbt, "_import_repo", lambda repo: g)
    monkeypatch.setattr(sys, "argv", ["sbt", "--repo", str(tmp_path), str(cert), "--toml", str(toml), *extra])
    code = sbt.main()
    return code, capsys.readouterr().out


def test_a_certificate_without_its_json_gives_no_reading_and_exits_3(monkeypatch, capsys, tmp_path):
    cert, toml, g = write_certificate(tmp_path, lambda seed, yaw: STILL, with_json=False)
    code, text = run_main_no_summary(monkeypatch, capsys, tmp_path, cert, toml, g)
    assert code == 3 and text.splitlines() == [
        f"READING: none  (NOT VALID: {cert / sbt.JSON_NAME} does not exist: (a) must reproduce the report's result block)"
    ]


def test_an_explicit_json_that_is_missing_gives_no_reading_and_exits_3(monkeypatch, capsys, tmp_path):
    cert, toml, g = write_certificate(tmp_path, lambda seed, yaw: STILL)
    missing = tmp_path / "nope.json"
    code, text = run_main_no_summary(monkeypatch, capsys, tmp_path, cert, toml, g, "--json", str(missing))
    assert code == 3 and text.splitlines()[-1].startswith(f"READING: none  (NOT VALID: {missing} does not exist")


def test_another_gate_kind_gives_no_reading_and_exits_3(monkeypatch, capsys, tmp_path):
    cert, toml, g = write_certificate(tmp_path, lambda seed, yaw: STILL)
    toml.write_text(TOML.replace(KIND, "stance_quality/v2"), encoding="utf-8")
    code, text = run_main_no_summary(monkeypatch, capsys, tmp_path, cert, toml, g)
    assert code == 3 and text.splitlines()[-1].startswith("READING: none  (NOT VALID: ")
    assert "declares gate_kind 'stance_quality/v2'" in text


def test_a_table_the_strict_reader_refuses_gives_no_reading_and_exits_3(monkeypatch, capsys, tmp_path):
    cert, toml, g = write_certificate(tmp_path, lambda seed, yaw: STILL)

    def refuse(path):
        raise ValueError(f"{path} row 7 has an unparsable panel_seed cell 'x'")

    g["read_panel"] = refuse
    code, text = run_main_no_summary(monkeypatch, capsys, tmp_path, cert, toml, g)
    assert code == 3 and text.splitlines()[-1].startswith("READING: none  (NOT VALID: main's strict reader refuses")


def test_an_incomplete_grid_gives_no_reading_and_exits_3(monkeypatch, capsys, tmp_path):
    cert, toml, g = write_certificate(tmp_path, lambda seed, yaw: STILL)
    g["read_panel"](None).policy.pop()  # the last (seed, heading) cell is gone
    g["grid_refusals"] = lambda policy, seeds, grid: (
        [] if len(policy) == len(seeds) * len(grid) else ["1 of 30 (seed, heading) cells are missing (+180 deg: 1)"]
    )
    code, text = run_main_no_summary(monkeypatch, capsys, tmp_path, cert, toml, g)
    assert code == 3 and text.splitlines()[-1].startswith("READING: none  (NOT VALID: the table is not the complete")
    assert "cells are missing" in text.splitlines()[-1]


def test_a_changed_reason_text_alone_is_not_reproduced_and_exits_3(monkeypatch, capsys, tmp_path):
    tight = {**STILL, "window_displacement_m": 0.012}
    cert, toml, g = write_certificate(tmp_path, lambda seed, yaw: tight)
    path = cert / sbt.CSV_NAME
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.reader(handle))
    rows[1][3] = rows[1][3].replace("0.012 against", "0.0120 against")
    with path.open("w", newline="", encoding="utf-8") as handle:
        csv.writer(handle).writerows(rows)
    code, _, summary = run_main(monkeypatch, capsys, tmp_path, cert, toml, g)
    rep = summary["reproduction"]
    assert code == 3 and (rep["clean_flag_mismatches"], rep["reason_text_mismatches"]) == (0, 1)


def test_a_flipped_horizon_flag_alone_is_not_reproduced_and_exits_3(monkeypatch, capsys, tmp_path):
    cert, toml, g = write_certificate(tmp_path, lambda seed, yaw: STILL)
    g["read_panel"](None).policy_reached_horizon[0] = False
    code, _, summary = run_main(monkeypatch, capsys, tmp_path, cert, toml, g)
    rep = summary["reproduction"]
    assert code == 3 and (rep["clean_flag_mismatches"], rep["reached_horizon_mismatches"]) == (0, 1)


@pytest.mark.parametrize(
    "field,value",
    [("horizon", 999), ("control_dt", 0.021), ("protocol", "other/v1"), ("heading_grid_deg", GRID[:-1]),
     ("policy_deterministic", False)],
)  # fmt: skip
def test_each_binding_stamp_that_differs_is_not_reproduced_and_exits_3(monkeypatch, capsys, tmp_path, field, value):
    cert, toml, g = write_certificate(tmp_path, lambda seed, yaw: STILL)
    setattr(g["read_panel"](None), field, value)
    code, _, summary = run_main(monkeypatch, capsys, tmp_path, cert, toml, g)
    assert code == 3 and summary["reproduction"]["binding_problems"][0].startswith(field)


def test_another_seed_block_is_not_reproduced_and_exits_3(monkeypatch, capsys, tmp_path):
    cert, toml, g = write_certificate(tmp_path, lambda seed, yaw: STILL)
    g["PUBLICATION_SEED_START"] = 7042  # the table's block (3042) is then not the certification panel's
    code, _, summary = run_main(monkeypatch, capsys, tmp_path, cert, toml, g)
    assert code == 3 and summary["reproduction"]["binding_problems"][0].startswith("seed_start: CSV 3042")


def test_a_missing_csv_gives_no_reading_and_exits_3(monkeypatch, capsys, tmp_path):
    cert, toml, g = write_certificate(tmp_path, lambda seed, yaw: STILL)
    (cert / sbt.CSV_NAME).unlink()
    code, text = run_main_no_summary(monkeypatch, capsys, tmp_path, cert, toml, g)
    assert code == 3 and text.splitlines()[-1].startswith("READING: none  (NOT VALID: ")
    assert f"{cert / sbt.CSV_NAME} does not exist" in text


def test_any_other_error_in_the_judgement_gives_no_reading_and_exits_3_not_1(monkeypatch, capsys, tmp_path):
    cert, toml, g = write_certificate(tmp_path, lambda seed, yaw: STILL)

    def crash(*args, **kwargs):
        raise KeyError("a cell main's gate did not expect")

    g["evaluate"] = crash
    monkeypatch.setattr(sbt, "_import_repo", lambda repo: g)
    monkeypatch.setattr(sys, "argv", ["sbt", "--repo", str(tmp_path), str(cert), "--toml", str(toml)])
    code = sbt.main()
    captured = capsys.readouterr()
    assert code == 3
    assert captured.out.splitlines() == [
        'READING: none  (NOT VALID: (a) could not be computed: KeyError: "a cell main\'s gate did not expect")'
    ]
    assert captured.err.startswith("Traceback") and "KeyError" in captured.err  # the traceback goes to stderr


@pytest.mark.parametrize(
    "where,key",
    [(None, "gate_sha256"), (None, "task_sha256"), ("handoff", "checkpoint_sha256"), ("handoff", "normalization_sha256")],
)  # fmt: skip
def test_a_report_json_of_another_certificate_is_not_reproduced_and_exits_3(monkeypatch, capsys, tmp_path, where, key):
    cert, toml, g = write_certificate(tmp_path, lambda seed, yaw: STILL)
    report = json.loads((cert / sbt.JSON_NAME).read_text(encoding="utf-8"))
    (report[where] if where else report)[key] = "sha256:another"
    (cert / sbt.JSON_NAME).write_text(json.dumps(report), encoding="utf-8")
    code, text, summary = run_main(monkeypatch, capsys, tmp_path, cert, toml, g)
    rep = summary["reproduction"]
    assert code == 3 and rep["json_result_differences"] == []  # the result block alone would have matched
    in_csv = getattr(g["read_panel"](None), key)
    assert rep["binding_problems"] == [
        f"{key}: JSON sha256:another vs CSV {in_csv} (the two files are not one certificate)"
    ]
    assert text.splitlines()[-1] == "READING: PASS  (NOT VALID: (a) did not reproduce)"


def test_a_zero_action_certificate_has_no_checkpoint_in_either_file_and_reproduces(monkeypatch, capsys, tmp_path):
    cert, toml, g = write_certificate(tmp_path, lambda seed, yaw: STILL)
    evidence = g["read_panel"](None)
    evidence.checkpoint_sha256 = evidence.normalization_sha256 = None  # main's reader turns an empty stamp into None
    report = json.loads((cert / sbt.JSON_NAME).read_text(encoding="utf-8"))
    report["handoff"] = {"checkpoint": None, "checkpoint_sha256": None, "normalization_sha256": None}
    (cert / sbt.JSON_NAME).write_text(json.dumps(report), encoding="utf-8")
    code, _, summary = run_main(monkeypatch, capsys, tmp_path, cert, toml, g)
    assert (code, summary["reading"], summary["reproduction"]["binding_problems"]) == (0, "PASS", [])


# ----- main's real gate code (the build branch holds a byte-identical copy) -----------------------------------------


def test_main_gate_code_has_every_name_the_tool_imports_and_setting_aside_removes_exactly_the_three_bars():
    from conftest import REPO_ROOT

    try:
        g = sbt._import_repo(REPO_ROOT)
        from environments.shared.curriculum.stance_gate_v2 import classify_stance_episode
        from environments.shared.gait.stance_metrics import episode_stance_metrics
        from environments.shared.tests.test_gait_stance_metrics import statue_trace
    except ImportError as exc:  # pragma: no cover - only without main's code
        pytest.skip(f"main's gate code does not import here: {exc}")
    import tomllib

    curriculum = tomllib.loads((REPO_ROOT / sbt.DEFAULT_TOML).read_text(encoding="utf-8"))["curriculum"]
    assert curriculum["gate_kind"] == g["KIND"]
    th = g["StanceV2Thresholds"].from_curriculum(curriculum)
    aside = dataclasses.replace(th, **{key: None for key in sbt.TIGHT_BARS})
    still = episode_stance_metrics(statue_trace(1000), settle_steps=int(curriculum.get("settle_steps", 200)))
    tight = dataclasses.replace(
        still, window_displacement_m=0.012, settle_peak_floor_force_bw=2.0, min_foot_load_share=0.16
    )
    for episode in (tight, dataclasses.replace(tight, all_feet_support=0.3)):
        full_keys = [g["reason_key"](r) for r in classify_stance_episode(episode, th, horizon=1000)]
        aside_keys = [g["reason_key"](r) for r in classify_stance_episode(episode, aside, horizon=1000)]
        assert set(sbt.TIGHT_BARS) <= set(full_keys)
        assert aside_keys == [key for key in full_keys if key not in sbt.TIGHT_BARS]
    stepping = dataclasses.replace(tight, all_feet_support=0.3)
    still_failing = [g["reason_key"](r) for r in classify_stance_episode(stepping, aside, horizon=1000)]
    assert "min_all_feet_support" in still_failing


# ----- the recheck's additions: three more exit-3 paths, and the seed bound in (b) -----


def _edit_report(cert, edit):
    report = json.loads((cert / sbt.JSON_NAME).read_text(encoding="utf-8"))
    edit(report)
    (cert / sbt.JSON_NAME).write_text(json.dumps(report), encoding="utf-8")


@pytest.mark.parametrize(
    "edit,expect",
    [
        (lambda r: r.__setitem__("passed", not r["passed"]), "passed: re-derived"),
        (lambda r: r.__setitem__("failures", ["another"]), "failures: the recorded list differs"),
    ],
)
def test_a_report_whose_top_level_verdict_differs_is_not_reproduced_exit_3(monkeypatch, capsys, tmp_path, edit, expect):
    cert, toml, g = write_certificate(tmp_path, lambda seed, yaw: STILL)
    _edit_report(cert, edit)
    code, text, summary = run_main(monkeypatch, capsys, tmp_path, cert, toml, g)
    assert code == 3
    assert any(d.startswith(expect) for d in summary["reproduction"]["json_result_differences"])


def test_a_report_without_its_handoff_block_beside_a_trained_table_is_not_one_certificate_exit_3(
    monkeypatch, capsys, tmp_path
):
    cert, toml, g = write_certificate(tmp_path, lambda seed, yaw: STILL)
    _edit_report(cert, lambda r: r.pop("handoff"))
    code, text, summary = run_main(monkeypatch, capsys, tmp_path, cert, toml, g)
    assert code == 3
    assert [p.split(":")[0] for p in summary["reproduction"]["binding_problems"]] == [
        "checkpoint_sha256",
        "normalization_sha256",
    ]


def test_a_report_without_its_result_block_gives_no_reading_exit_3(monkeypatch, capsys, tmp_path):
    cert, toml, g = write_certificate(tmp_path, lambda seed, yaw: STILL)
    _edit_report(cert, lambda r: r.pop("result"))
    code, text = run_main_no_summary(monkeypatch, capsys, tmp_path, cert, toml, g)
    assert code == 3, text
    assert text.strip().splitlines()[-1].startswith("READING: none  (NOT VALID: ")
    assert "has no result block" in text


def test_each_heading_passing_with_the_bars_set_aside_but_the_seed_bound_failing_reads_not_sound(
    monkeypatch, capsys, tmp_path
):
    tight = {**STILL, "window_displacement_m": 0.012}
    stepping = {(3042, -90.0), (3043, -45.0)}  # one stepping seed per heading: each heading 4/5, every heading 3/5
    cert, toml, g = write_certificate(
        tmp_path, lambda seed, yaw: {**tight, "all_feet_support": 0.3} if (seed, yaw) in stepping else tight
    )
    code, text, summary = run_main(monkeypatch, capsys, tmp_path, cert, toml, g)
    assert all(h["tight_set_aside"]["passed"] for h in summary["headings"])
    assert summary["tight_set_aside"]["n_clean_seeds"] == 3
    assert (code, summary["reading"]) == (1, "NOT SOUND")
