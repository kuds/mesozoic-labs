"""The 'sound but tight' reading of a six-heading stance certificate, applied by the repository's own gate code.

Report only.  It changes no verdict and judges nothing the certificate has not already measured: it reads a
certificate's per-episode grid (stance_heading_panel_selected.csv) and the stage TOML's bars, and re-applies the
stance_quality_heading/v1 rule twice through the repository's own functions (no re-implementation of the rule):

  (a) with every declared bar -- this must reproduce the certificate's own verdict, its clean seed count, every
      heading's clean count, rails and per-bar counts, and every episode's recorded clean flag and reasons, and the
      report JSON must name the table's gate, task, checkpoint and normalisation digests, or there is no reading
      (exit 3): a re-reading that cannot reproduce its source proves nothing;
  (b) with the three tight per-episode bars set aside (max_window_displacement_m, max_settle_peak_floor_force_bw,
      min_foot_load_share): those three criteria are not applied at all, exactly as an undeclared optional
      criterion is not applied (stance_gate_v2.classify_stance_episode skips a bar that is None), and every other
      bar, the horizon, the per-heading clean_stance_lcb bar, both rails and the seed-clean bound are unchanged.

The reading is SOUND BUT TIGHT when (a) fails and (b) passes; PASS when (a) passes; otherwise NOT SOUND (the
certificate fails on more than the three tight bars).

Exits: 0 for PASS or SOUND BUT TIGHT, 1 for NOT SOUND, 3 for no reading.  No reading is either (a) computed but not
reproduced (the report is printed with "NOT REPRODUCED", and its last line is "READING: <word>  (NOT VALID: (a) did
not reproduce)"), or (a) not computed or compared at all (the only line on stdout is "READING: none  (NOT VALID:
<why>)"): a missing CSV or report JSON, a report JSON that is not an object or has no result block, another gate
kind, a table main's strict reader refuses, a grid main's gate refuses (a missing, repeated or off-grid cell), or any
other error (its traceback goes to stderr first).  Nothing else exits 1 (argparse's own usage errors exit 2).

Usage (read-only; the CSV/JSON are read as data, nothing in them is run):

  python -I -B stance_sound_but_tight.py --repo CLONE CERT_DIR_OR_CSV [--toml STAGE.toml] [--json REPORT.json]
         [--out SUMMARY.json]

CLONE is a checkout of the repository whose environments/shared/curriculum code judged the certificate.  --toml
defaults to CLONE/configs/triceratops_horridus/robot/stance.toml.  --json defaults to the stance_heading_report.json
beside the CSV and is required: its recorded verdict is compared field by field with (a), and its gate, task and
handoff checkpoint and normalisation digests with the CSV's stamps.
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import json
import math
import statistics
import sys
import tomllib
import traceback
from pathlib import Path
from typing import Any

#: The three per-episode bars the reading sets aside, as the step sheet's 2.7 fixes them before the run (D67's
#: question named the drift and settle force bars as the tight ones; the load share bar, which the 20,000-step
#: scout also fails, is the lead's addition). Their values come from stance.toml [curriculum].
TIGHT_BARS: tuple[str, ...] = ("max_window_displacement_m", "max_settle_peak_floor_force_bw", "min_foot_load_share")
DEFAULT_TOML = Path("configs/triceratops_horridus/robot/stance.toml")
CSV_NAME = "stance_heading_panel_selected.csv"
JSON_NAME = "stance_heading_report.json"


class NoReading(Exception):
    """(a) cannot be re-derived from the certificate: there is no reading (exit 3)."""


def _import_repo(repo: Path) -> dict[str, Any]:
    root = str(repo.resolve())
    if root not in sys.path:
        sys.path.insert(0, root)
    from environments.shared.constants import PUBLICATION_SEED_START
    from environments.shared.curriculum.gate_schema import gate_config_sha256, gate_config_view
    from environments.shared.curriculum.stance_gate_v2 import (
        EPISODE_CRITERIA,
        StanceV2Thresholds,
        reason_key,
        unrecorded_criteria,
    )
    from environments.shared.curriculum.stance_heading_gate import (
        HEADING_GRID_DEG,
        HEADING_PROTOCOL,
        STANCE_HEADING_GATE_KIND,
        evaluate_stance_heading_gate,
        grid_refusals,
        read_stance_heading_panel,
        statue_references,
    )
    from environments.shared.gait.stance_metrics import STANCE_METRIC_FIELDS

    return {
        "PUBLICATION_SEED_START": PUBLICATION_SEED_START,
        "gate_config_sha256": gate_config_sha256,
        "gate_config_view": gate_config_view,
        "EPISODE_CRITERIA": EPISODE_CRITERIA,
        "StanceV2Thresholds": StanceV2Thresholds,
        "reason_key": reason_key,
        "unrecorded_criteria": unrecorded_criteria,
        "HEADING_GRID_DEG": HEADING_GRID_DEG,
        "HEADING_PROTOCOL": HEADING_PROTOCOL,
        "KIND": STANCE_HEADING_GATE_KIND,
        "evaluate": evaluate_stance_heading_gate,
        "grid_refusals": grid_refusals,
        "read_panel": read_stance_heading_panel,
        "statue_references": statue_references,
        "STANCE_METRIC_FIELDS": STANCE_METRIC_FIELDS,
    }


def _same(a: Any, b: Any) -> bool:
    """Deep equality with NaN equal to NaN and a tuple equal to a list (a JSON round trip of as_dict())."""
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return (math.isnan(a) and math.isnan(b)) if isinstance(a, float) and math.isnan(a) else a == b
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_same(a[k], b[k]) for k in a)
    return type(a) is type(b) and a == b


def _diff_paths(a: Any, b: Any, path: str = "") -> list[str]:
    if _same(a, b):
        return []
    if isinstance(a, dict) and isinstance(b, dict):
        out: list[str] = []
        for key in sorted(set(a) | set(b), key=str):
            if key not in a or key not in b:
                out.append(f"{path}.{key}: only in {'re-derived' if key in a else 'recorded'}")
            else:
                out.extend(_diff_paths(a[key], b[key], f"{path}.{key}"))
        return out
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)) and len(a) == len(b):
        out = []
        for index, (x, y) in enumerate(zip(a, b)):
            out.extend(_diff_paths(x, y, f"{path}[{index}]"))
        return out
    return [f"{path}: re-derived {a!r}, recorded {b!r}"]


def _tight_stats(values: list[float], direction: str, bar: float) -> dict[str, Any]:
    finite = [v for v in values if math.isfinite(v)]
    worst = (max(finite) if direction == "max" else min(finite)) if finite else math.nan
    fails = sum(1 for v in values if not math.isfinite(v) or (v > bar if direction == "max" else v < bar))
    return {
        "bar": bar,
        "direction": direction,
        "median": statistics.median(finite) if finite else math.nan,
        "worst": worst,
        "n_fail": fails,
        "n_unmeasured": len(values) - len(finite),
        "n": len(values),
    }


def judge(repo: Path, csv_path: Path, toml_path: Path, json_path: Path) -> dict[str, Any]:
    g = _import_repo(repo)
    config = tomllib.loads(toml_path.read_text(encoding="utf-8"))
    curriculum = dict(config.get("curriculum", {}))  # config.load_stage_config keeps it raw (config.py:515, :575)
    env = dict(config.get("env", {}))
    if curriculum.get("gate_kind") != g["KIND"]:
        raise NoReading(f"{toml_path} declares gate_kind {curriculum.get('gate_kind')!r}, not {g['KIND']!r}")
    thresholds = g["StanceV2Thresholds"].from_curriculum(curriculum)
    # The stage's horizon and control step, as the certificate builder and the judge read them
    # (reporting/stance_report.py:2152-2153; reporting/gates.py:1068).
    horizon = int(env.get("max_episode_steps", 1000))
    control_dt = float(env.get("timestep", 0.002)) * int(env.get("frame_skip", 5))
    gate_sha = g["gate_config_sha256"](g["gate_config_view"](curriculum))

    try:
        evidence = g["read_panel"](csv_path)  # strict reader: refuses a v2 panel, a mixed stamp, an unparsable cell
    except ValueError as exc:
        raise NoReading(f"main's strict reader refuses the table: {exc}") from exc
    binding: list[str] = []
    if evidence.gate_sha256 != gate_sha:
        binding.append(f"gate_sha256: CSV {evidence.gate_sha256} vs TOML {gate_sha} (the bars are not the ones scored)")
    if evidence.horizon != horizon:
        binding.append(f"horizon: CSV {evidence.horizon} vs TOML {horizon}")
    if abs(evidence.control_dt - control_dt) > 1e-9:  # publication's tolerance (result_bundle/evidence.py:893)
        binding.append(f"control_dt: CSV {evidence.control_dt!r} vs TOML {control_dt!r}")
    if evidence.protocol != g["HEADING_PROTOCOL"]:
        binding.append(f"protocol: CSV {evidence.protocol!r} vs {g['HEADING_PROTOCOL']!r}")
    if tuple(evidence.heading_grid_deg) != tuple(g["HEADING_GRID_DEG"]):
        binding.append(f"heading_grid_deg: CSV {evidence.heading_grid_deg} vs {g['HEADING_GRID_DEG']}")
    if not evidence.policy_deterministic:
        binding.append("policy_deterministic is false (the judge refuses a stochastic certificate)")
    seeds = list(range(evidence.seed_start, evidence.seed_start + evidence.n_seeds))
    grid_problems = g["grid_refusals"](evidence.policy, seeds=seeds, grid=g["HEADING_GRID_DEG"])
    if grid_problems:
        raise NoReading(
            "the table is not the complete grid of its seed block x the six headings: " + "; ".join(grid_problems)
        )
    unrecorded = g["unrecorded_criteria"](thresholds, set(g["STANCE_METRIC_FIELDS"]) - set(evidence.absent_metrics))
    binding.extend(f"no column for the declared {key} ({metric})" for key, metric in unrecorded)
    notes: list[str] = []
    if evidence.seed_start != g["PUBLICATION_SEED_START"]:
        binding.append(
            f"seed_start: CSV {evidence.seed_start} vs the certification panel's {g['PUBLICATION_SEED_START']} "
            "(an audit grid, which the judge refuses as gate evidence)"
        )

    # The statue reference: only a statue-relative criterion reads it (gates.py:1133-1149); when one is declared,
    # each heading's statue rows are re-reduced and must match the reference the rows stamp.
    if thresholds.declares_statue_criteria():
        statue_by_heading = g["statue_references"](evidence.statue, horizon=horizon)
        for yaw, ref in statue_by_heading.items():
            stamped = evidence.statue_by_heading.get(yaw)
            if stamped is None or not _same(stamped.as_dict(), ref.as_dict()):
                binding.append(f"statue reference at {yaw:+g}: stamped {stamped} vs re-reduced {ref}")
    else:
        statue_by_heading = {yaw: None for yaw in g["HEADING_GRID_DEG"]}

    def run(th: Any) -> Any:
        return g["evaluate"](
            evidence.policy,
            th,
            horizon=horizon,
            seeds=seeds,
            statue_by_heading=statue_by_heading,
            control_dt=control_dt,
        )

    full = run(thresholds)
    aside_thresholds = dataclasses.replace(thresholds, **{key: None for key in TIGHT_BARS})
    aside = run(aside_thresholds)

    # (a) must reproduce the CSV's own per-episode classification: clean flag and reasons text.
    with csv_path.open(newline="", encoding="utf-8") as source:
        raw_policy = [row for row in csv.DictReader(source) if (row.get("role") or "").strip() == "policy"]
    rederived: dict[tuple[int, float], tuple[str, ...]] = {}
    for yaw, result in full.per_heading:
        for seed, reasons in zip(seeds, result.episode_reasons):
            rederived[(seed, yaw)] = reasons
    flag_mismatch, reason_mismatch = [], []
    for episode, recorded_clean, raw in zip(evidence.policy, evidence.policy_clean, raw_policy):
        reasons = rederived[(episode.seed, episode.yaw_deg)]
        if recorded_clean != (not reasons):
            flag_mismatch.append((episode.seed, episode.yaw_deg))
        if (raw.get("reasons") or "") != "; ".join(reasons):
            reason_mismatch.append((episode.seed, episode.yaw_deg))
    reached_mismatch = sum(
        1 for ep, rec in zip(evidence.policy, evidence.policy_reached_horizon) if rec != (ep.metrics.length >= horizon)
    )

    report = json.loads(json_path.read_text(encoding="utf-8"))  # data only; main() refuses a missing file
    if not isinstance(report, dict) or not isinstance(report.get("result"), dict):
        raise NoReading(f"{json_path} has no result block: (a) has nothing to reproduce")
    handoff = report.get("handoff") or {}
    for field, in_json, in_csv in (
        ("gate_sha256", report.get("gate_sha256"), evidence.gate_sha256),
        ("task_sha256", report.get("task_sha256"), evidence.task_sha256),
        ("checkpoint_sha256", handoff.get("checkpoint_sha256"), evidence.checkpoint_sha256),
        ("normalization_sha256", handoff.get("normalization_sha256"), evidence.normalization_sha256),
    ):
        if in_json != in_csv:  # a zero-action certificate has none in either file (None both ways)
            binding.append(f"{field}: JSON {in_json} vs CSV {in_csv} (the two files are not one certificate)")
    recorded: dict[str, Any] = {
        "passed": report.get("passed"),
        "n_clean_seeds": (report.get("result") or {}).get("n_clean_seeds"),
        "clean_seed_lcb": (report.get("result") or {}).get("clean_seed_lcb"),
        "per_heading_n_clean": [h.get("n_clean") for h in (report.get("result") or {}).get("per_heading", [])],
        "gate_sha256": report.get("gate_sha256"),
    }
    json_diffs: list[str] = _diff_paths(full.as_dict(), report.get("result"), "result")
    if report.get("passed") != full.passed:
        json_diffs.append(f"passed: re-derived {full.passed}, recorded {report.get('passed')}")
    if list(report.get("failures") or []) != list(full.failures):
        json_diffs.append("failures: the recorded list differs from the re-derived one")

    reproduced = not (binding or flag_mismatch or reason_mismatch or reached_mismatch or json_diffs)

    # Per heading: clean both ways, rails, per-bar failure counts, episodes failing only the tight bars, tight stats.
    metric_of = {key: (metric, direction) for key, metric, direction in g["EPISODE_CRITERIA"]}
    headings: list[dict[str, Any]] = []
    for (yaw, r_full), (_, r_aside) in zip(full.per_heading, aside.per_heading):
        only_tight = sum(
            1
            for reasons in r_full.episode_reasons
            if reasons and {g["reason_key"](reason) for reason in reasons} <= set(TIGHT_BARS)
        )
        episodes = [rederived_episode for rederived_episode in evidence.policy if rederived_episode.yaw_deg == yaw]
        by_seed = {episode.seed: episode.metrics for episode in episodes}
        tight = {}
        for key in TIGHT_BARS:
            metric, direction = metric_of[key]
            values = [float(getattr(by_seed[seed], metric)) for seed in seeds]
            tight[key] = _tight_stats(values, direction, float(getattr(thresholds, key)))
        headings.append(
            {
                "yaw_deg": yaw,
                "all_bars": {
                    "passed": r_full.passed,
                    "n_clean": r_full.n_clean,
                    "clean_lcb": r_full.clean_lcb,
                    "failures": list(r_full.failures),
                },
                "tight_set_aside": {
                    "passed": r_aside.passed,
                    "n_clean": r_aside.n_clean,
                    "clean_lcb": r_aside.clean_lcb,
                    "failures": list(r_aside.failures),
                },
                "n_episodes": r_full.n_episodes,
                "mean_reward": r_full.mean_reward,
                "full_horizon_fraction": r_full.full_horizon_fraction,
                "criterion_failures_all_bars": dict(r_full.criterion_failures),
                "criterion_failures_tight_set_aside": dict(r_aside.criterion_failures),
                "episodes_failing_only_tight_bars": only_tight,
                "tight_bar_values": tight,
            }
        )

    if full.passed:
        reading = "PASS"
    elif aside.passed:
        reading = "SOUND BUT TIGHT"
    else:
        reading = "NOT SOUND"
    unmeasured_tight = sum(
        1
        for episode in evidence.policy
        for key in TIGHT_BARS
        if not math.isfinite(float(getattr(episode.metrics, metric_of[key][0])))
    )
    return {
        "csv": str(csv_path),
        "toml": str(toml_path),
        "json": str(json_path),
        "gate_sha256_toml": gate_sha,
        "gate_sha256_csv": evidence.gate_sha256,
        "task_sha256_csv": evidence.task_sha256,
        "horizon": horizon,
        "control_dt": control_dt,
        "seeds": [seeds[0], seeds[-1]],
        "checkpoint_sha256_csv": evidence.checkpoint_sha256,
        "notes": notes,
        "rails": {
            "min_avg_reward": thresholds.min_avg_reward,
            "min_full_horizon_fraction": thresholds.min_full_horizon_fraction,
            "min_clean_stance_lcb": thresholds.min_clean_stance_lcb,
            "min_eval_episodes": thresholds.min_eval_episodes,
        },
        "set_aside": list(TIGHT_BARS),
        "reproduction": {
            "reproduced": reproduced,
            "binding_problems": binding,
            "clean_flag_mismatches": len(flag_mismatch),
            "reason_text_mismatches": len(reason_mismatch),
            "reached_horizon_mismatches": reached_mismatch,
            "recorded_json": recorded,
            "json_result_differences": json_diffs,
        },
        "all_bars": {
            "passed": full.passed,
            "n_clean_seeds": full.n_clean_seeds,
            "n_seeds": full.n_seeds,
            "clean_seed_lcb": full.clean_seed_lcb,
            "failures": list(full.failures),
        },
        "tight_set_aside": {
            "passed": aside.passed,
            "n_clean_seeds": aside.n_clean_seeds,
            "n_seeds": aside.n_seeds,
            "clean_seed_lcb": aside.clean_seed_lcb,
            "failures": list(aside.failures),
        },
        "tight_metric_unmeasured_cells": unmeasured_tight,
        "headings": headings,
        "reading": reading,
    }


def _g(value: float) -> str:
    return "nan" if not math.isfinite(value) else f"{value:.6g}"


def render(summary: dict[str, Any]) -> str:
    lines: list[str] = []
    rep = summary["reproduction"]
    lines.append(f"certificate  {summary['csv']}")
    lines.append(f"bars         {summary['toml']}  gate {summary['gate_sha256_toml']}")
    lines.append(
        f"grid         seeds {summary['seeds'][0]}-{summary['seeds'][1]} x 6 headings, horizon "
        f"{summary['horizon']}, control_dt {summary['control_dt']:g}; task {summary['task_sha256_csv']}; "
        f"checkpoint {summary['checkpoint_sha256_csv']}"
    )
    for note in summary["notes"]:
        lines.append(f"NOTE: {note}")
    lines.append(
        f"(a) reproduction with every bar: {'REPRODUCED' if rep['reproduced'] else 'NOT REPRODUCED'}"
        f" (binding problems {len(rep['binding_problems'])}, clean-flag mismatches {rep['clean_flag_mismatches']},"
        f" reason-text mismatches {rep['reason_text_mismatches']}, reached-horizon mismatches"
        f" {rep['reached_horizon_mismatches']}, JSON result differences "
        f"{'n/a' if rep['json_result_differences'] is None else len(rep['json_result_differences'])})"
    )
    for problem in rep["binding_problems"]:
        lines.append(f"    binding: {problem}")
    for diff in (rep["json_result_differences"] or [])[:20]:
        lines.append(f"    json: {diff}")
    if rep["recorded_json"] is not None:
        r = rep["recorded_json"]
        lines.append(
            f"    recorded: passed {r['passed']}, clean seeds {r['n_clean_seeds']}, clean_seed_lcb "
            f"{_g(r['clean_seed_lcb'])}, per-heading clean {r['per_heading_n_clean']}"
        )
    a, b = summary["all_bars"], summary["tight_set_aside"]
    lines.append(
        f"verdict      every bar: {'PASS' if a['passed'] else 'FAIL'}   "
        f"tight three set aside: {'PASS' if b['passed'] else 'FAIL'}"
    )
    lines.append(
        f"seeds clean at all six headings: every bar {a['n_clean_seeds']}/{a['n_seeds']} (LCB95 "
        f"{_g(a['clean_seed_lcb'])}); tight set aside {b['n_clean_seeds']}/{b['n_seeds']} (LCB95 "
        f"{_g(b['clean_seed_lcb'])}); bar {summary['rails']['min_clean_stance_lcb']}"
    )
    rails = summary["rails"]
    lines.append(
        f"rails        mean_reward >= {rails['min_avg_reward']}, full_horizon_fraction >= "
        f"{rails['min_full_horizon_fraction']} (per heading, unchanged by the set-aside)"
    )
    lines.append("")
    lines.append(
        "heading  clean(all)  lcb(all)  clean(aside)  lcb(aside)  pass(all/aside)  mean_reward  full_hor  only-tight"
    )
    for h in summary["headings"]:
        lines.append(
            f"{h['yaw_deg']:+7g}  {h['all_bars']['n_clean']:>5}/{h['n_episodes']:<4} {_g(h['all_bars']['clean_lcb']):>8}"
            f"  {h['tight_set_aside']['n_clean']:>7}/{h['n_episodes']:<4} {_g(h['tight_set_aside']['clean_lcb']):>8}"
            f"  {('P' if h['all_bars']['passed'] else 'F')}/{('P' if h['tight_set_aside']['passed'] else 'F'):<13}"
            f"  {h['mean_reward']:>11.2f}  {h['full_horizon_fraction']:>8.3f}  {h['episodes_failing_only_tight_bars']:>10}"
        )
    lines.append("")
    keys = list(summary["headings"][0]["criterion_failures_all_bars"])
    lines.append(f"per-bar failure counts (every bar), episodes of {summary['headings'][0]['n_episodes']} per heading:")
    lines.append(f"  {'criterion':36s}" + "".join(f"{h['yaw_deg']:>+8g}" for h in summary["headings"]))
    for key in keys:
        lines.append(
            f"  {key:36s}" + "".join(f"{h['criterion_failures_all_bars'].get(key, 0):>8}" for h in summary["headings"])
        )
    lines.append("")
    lines.append("the three tight bars: median / worst per heading (n failing, n unmeasured)")
    for key in summary["set_aside"]:
        stats0 = summary["headings"][0]["tight_bar_values"][key]
        lines.append(f"  {key} ({'<=' if stats0['direction'] == 'max' else '>='} {stats0['bar']:g})")
        for h in summary["headings"]:
            s = h["tight_bar_values"][key]
            lines.append(
                f"    {h['yaw_deg']:+5g}: median {_g(s['median']):>10}  worst {_g(s['worst']):>10}  "
                f"fail {s['n_fail']:>2}/{s['n']}  unmeasured {s['n_unmeasured']}"
            )
    lines.append("")
    if summary["tight_metric_unmeasured_cells"]:
        lines.append(
            f"NOTE: {summary['tight_metric_unmeasured_cells']} (episode, tight bar) cells are unmeasured; set "
            "aside they are not applied, whereas a bar moved to +/-inf would still fail them."
        )
    for failure in b["failures"]:
        lines.append(f"  still failing with the tight three set aside: {failure}")
    lines.append(
        f"READING: {summary['reading']}"
        + ("" if summary["reproduction"]["reproduced"] else "  (NOT VALID: (a) did not reproduce)")
    )
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("certificate", help=f"the certificate directory or its {CSV_NAME}")
    parser.add_argument("--repo", required=True, help="a checkout of the repository (its gate code is used)")
    parser.add_argument("--toml", help=f"the stage TOML (default: REPO/{DEFAULT_TOML})")
    parser.add_argument("--json", help=f"the certificate's {JSON_NAME} (default: beside the CSV; required)")
    parser.add_argument("--out", help="also write the summary as JSON here")
    args = parser.parse_args()
    repo = Path(args.repo)
    target = Path(args.certificate)
    csv_path = target / CSV_NAME if target.is_dir() else target
    toml_path = Path(args.toml) if args.toml else repo / DEFAULT_TOML
    json_path = Path(args.json) if args.json else (csv_path.parent / JSON_NAME)
    try:
        if not csv_path.is_file():
            raise NoReading(f"{csv_path} does not exist: there is no table to re-read")
        if not json_path.is_file():
            raise NoReading(f"{json_path} does not exist: (a) must reproduce the report's result block")
        summary = judge(repo, csv_path, toml_path, json_path)
        text = render(summary)
        if args.out:
            Path(args.out).write_text(json.dumps(summary, indent=1, default=str) + "\n", encoding="utf-8")
    except NoReading as exc:
        print(f"READING: none  (NOT VALID: {exc})")
        return 3
    except Exception as exc:  # anything else that stops (a) is no reading too, never NOT SOUND's exit 1
        traceback.print_exc()
        sys.stderr.flush()
        print(f"READING: none  (NOT VALID: (a) could not be computed: {type(exc).__name__}: {exc})")
        return 3
    print(text)
    if not summary["reproduction"]["reproduced"]:
        return 3
    return {"PASS": 0, "SOUND BUT TIGHT": 0, "NOT SOUND": 1}[summary["reading"]]


if __name__ == "__main__":
    raise SystemExit(main())
