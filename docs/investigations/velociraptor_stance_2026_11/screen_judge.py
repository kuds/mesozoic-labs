"""The fixed judge of the Velociraptor stance-drift screens (VELOCIRAPTOR_STANCE_DRIFT_2026_11.md §5).

Reads one stance stage directory (``<run>/01_stance``) as the notebook writes it, and the
``stance_gate_report.py`` output directories of its 1M and 2M archives, and prints each pre-registered
readout beside the control's value and its bar, then the verdict for that seed. It reads files only:
``numpy.load(..., allow_pickle=False)`` and the csv module, so a downloaded run directory is safe to point at.
Run it from the root of a checkout of the screen branch (§5 names the commit of this file that judges B'):

    python docs/investigations/velociraptor_stance_2026_11/screen_judge.py STAGE_DIR \\
        --report-1m OUT/1M --report-2m OUT/2M

Each readout reads ``ok``, ``FAIL`` or ``not reached`` (its data does not cover the window yet, or is missing).
Any FAIL fails the seed; otherwise any ``not reached`` leaves it INCOMPLETE; PASS needs every readout ``ok``. A run
whose recorded digests are not arm A's or arm B's reads NOT A SCREEN RUN whatever its readouts.

The live readouts (no simulation):

* the critic lean probe: the first update after which the 8-update running mean of
  V(ankle_minus_0.03) - V(statue) (``policy_probe.npz`` ``bank_value_now``) stays above 0 for 25 updates
  (control 139264 / 172032; no T. rex run ever); FAIL if that happens before 1M. ``ok`` only once the probe holds
  25 updates past 1M, so an onset just under 1M cannot be missed;
* ``gate_progress.npz`` ``leg_dc_l_r_mean_hip_pitch_deg`` at the 1M evaluation (control 6.16 / 6.05); FAIL above 2;
* the worse ankle's DC at 1M, min(mean +- (L - R) / 2) of ``leg_dc_l_r_mean_ankle_deg`` and
  ``leg_dc_l_minus_r_ankle_deg`` (control -2.68 / -3.08); FAIL below -1;
* the median ``com_fore_aft_mean_m`` of the truncated training episodes in [0.5M, 1M) (``train_episodes.csv``;
  control 0.084 / 0.092 m); FAIL above 0.075;
* the training fall share (episodes not ``truncated``) in [0.5M, 1M) and [1M, 2M) (control 18.7% / 16.7% and
  7.8% / 6.4%); FAIL above the worse control seed's, 18.7% and 7.8%.

The offline bars, per archive report (the policy rows; 40 seeds x 6 headings, rolled on seeds 3042-3081):

* the lighter metatarsal pad's share of its foot's window load, min(``support_geom_share``[0], [3]) (the support
  geoms are r_mtp_pad, r_toe_d3_geom, r_toe_d4_geom, l_mtp_pad, l_toe_d3_geom, l_toe_d4_geom), at least 0.15 at
  every heading on at least 36 of 40 seeds (statue least 0.267, the certified s46 handoff 0.169, the control's
  1M-11M archives 0.000); a NaN share counts as below the bar;
* ``min_support_geom_duty`` >= 0.5 and ``min_support_geom_coverage`` >= 0.8 at every heading on 40 of 40 seeds;
* no episode ends early.

A report rolled on another panel size or start seed reads ``not reached``, as do the same checkpoint given twice.
The bars are proposed values set nearer the statue than the drift, not calibrated ones.

``--screen b-prime`` judges the amended screen B' instead (§5, "The amended screen B′"). B' was written after the
registered screen's four seeds were judged, and before its own seeds trained. Three rules differ; everything else
is the same:

* the critic lean probe fails only if the smoothed gap stays above 0.02 (not 0) for 25 updates from before 1M; a
  non-finite probe value reads ``not reached``;
* each archive allows one panel seed that ends early (the stance gate's own panel rail allows one hop or fall per
  heading); an early-ended seed fails the pad bar, so it counts against the pad bar's 36 of 40;
* the duty and coverage bars are read on the seeds that reach the horizon.

B' counts only arm B, trained with four environments (seeded seed to seed + 3) on the training seeds in
``BPRIME_SEEDS``, whose environments no run of this screen used (the controls 42 and 46 and the registered screens
43 and 44 used 42-49), from B''s launch commit (``BPRIME_REFS``): a run that records any other commit, the arm B
commits that predate B' (``PRE_BPRIME_REFS``) among them, does not count. Its offline reports must roll the stage's
own archives and task: ``STAGE/models/stage1_<N>_steps.zip`` and ``stage1_vecnormalize_<N>_steps.pkl`` must be
present with the sha256s the report records (``checkpoint_sha256``, ``normalization_sha256``), and the report's
``task_sha256`` must be the one stage_config.json records. Otherwise that archive reads ``not reached``, and the seed
reads INCOMPLETE until the archive is rolled again (or copied, when ``models/`` is missing). Any other run prints its
readouts with the verdict NOT A B' RUN (another arm), NOT COUNTED (another seed, environment count or commit) or
UNVERIFIED (no stage_config.json; or no seed, environment count or full 40-character commit in it). In B' mode the
judge prints its own sha256, so each verdict names the judge that gave it.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import sys
from pathlib import Path

import numpy as np

ONE_M, TWO_M = 1_000_000, 2_000_000
LEAN_SMOOTH, LEAN_HOLD = 8, 25
HIP_BAR_DEG, ANKLE_BAR_DEG, COM_BAR_M = 2.0, -1.0, 0.075
FALL_BARS = ((500_000, ONE_M, 0.187), (ONE_M, TWO_M, 0.078))
PAD_BAR, PAD_MIN_SEEDS, PANEL_SEEDS, PANEL_START = 0.15, 36, 40, 3042
PAD_INDICES = (0, 3)
#: (task, recipe) digest prefixes as each arm's stage_config.json records them, the critic phase on (§5).
ARMS = {
    ("9bb2c75d", "752fd4bd"): "control (main 02d5551e)",
    ("04770e4f", "752fd4bd"): "arm A",
    ("04770e4f", "08ac74b7"): "arm B",
}
SCREEN_ARMS = {"arm A", "arm B"}
#: The amended screen B': its probe threshold, its allowance of early-ended panel seeds per archive, the one arm it
#: judges, and its two training seeds. Each run steps four environments seeded seed to seed + 3; the controls
#: (42, 46) and the registered screens (43, 44) used 42-49, so B' takes 50 (50-53) and 54 (54-57).
BPRIME_LEAN_DELTA, BPRIME_MAX_EARLY, BPRIME_ARM = 0.02, 1, "arm B"
BPRIME_SEEDS = frozenset({50, 54})
#: The environments each B' run steps: its seeds keep their environments apart from 42-49 only at four.
BPRIME_N_ENVS = 4
#: B''s launch commit, the only commit a B' run may record. Its training code is arm B's launch ref (760d2871); it
#: differs from that ref only in this file and the investigation doc.
BPRIME_REFS = frozenset({"6239796699dc905d177d17b3e3cde44fab0f8c24"})
FULL_COMMIT = re.compile(r"[0-9a-f]{40}")
#: The commits that train arm B and predate B' (arm B, its review fixes, its PR 714 rebuild, the launch refs).
PRE_BPRIME_REFS = frozenset(
    {
        "ca6c37cddbfb67721800260181501cc42ebea0f3",
        "d0489efb40cccc6b376ed88bf67077a32876ac3d",
        "760d287121a9f9bf0e836a37acca1a659a4e4aa7",
        "94302b0fe67915cd0dc09308b894799ba3a249ba",
    }
)
STAGE_FILES = ("gate_progress.npz", "policy_probe.npz", "train_episodes.csv")
PANEL_CSV = "stance_heading_panel_selected.csv"


def arm_of(stage: Path) -> tuple[str | None, str]:
    """The arm the run's recorded digests name (None when it has no stage_config.json), and a printable line."""
    path = stage / "stage_config.json"
    if not path.exists():
        return None, "unverified (no stage_config.json)"
    record = json.loads(path.read_text(encoding="utf-8"))
    task = record["task_fingerprint"]["task_sha256"].removeprefix("sha256:")[:8]
    recipe = record["run"]["hyperparameters_sha256"].removeprefix("sha256:")[:8]
    arm = ARMS.get((task, recipe), "UNKNOWN")
    return arm, f"{arm} (task {task}, recipe {recipe})"


def recorded(stage: Path) -> dict[str, int | str | None]:
    """The training seed, environment count, git commit and task digest the run's stage_config.json records.

    Each is None when absent or of the wrong type.
    """
    path = stage / "stage_config.json"
    record = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    run = record.get("run") if isinstance(record.get("run"), dict) else {}
    fingerprint = record.get("task_fingerprint") if isinstance(record.get("task_fingerprint"), dict) else {}

    def count(value: object) -> int | None:
        return value if isinstance(value, int) and not isinstance(value, bool) else None

    def text(value: object) -> str | None:
        return value if isinstance(value, str) and value else None

    return {
        "seed": count(run.get("seed")),
        "n_envs": count(run.get("n_envs")),
        "commit": text(record.get("git_commit")),
        "task": text(fingerprint.get("task_sha256")),
    }


def bprime_standing(arm: str | None, run: dict[str, int | str | None]) -> str | None:
    """Why a run cannot count toward B' (None when it can): its arm, seed, environment count or commit."""
    seed, n_envs, commit = run["seed"], run["n_envs"], run["commit"]
    if arm is None:
        return "UNVERIFIED (B' reads the arm from stage_config.json)"
    if arm != BPRIME_ARM:
        return f"NOT A B' RUN (B' judges {BPRIME_ARM} only)"
    if seed is None or n_envs is None or commit is None:
        return "UNVERIFIED (B' reads the seed, the environment count and the commit from stage_config.json)"
    if not FULL_COMMIT.fullmatch(str(commit)):
        return f"UNVERIFIED (git_commit {str(commit)[:40]!a} is not a full 40-character commit)"
    if seed not in BPRIME_SEEDS:
        return f"NOT COUNTED (seed {seed}: B' counts only seeds {sorted(BPRIME_SEEDS)})"
    if n_envs != BPRIME_N_ENVS:
        return f"NOT COUNTED ({n_envs} training environments: B' counts only runs with {BPRIME_N_ENVS})"
    if commit in PRE_BPRIME_REFS:
        return f"NOT COUNTED (trained from {str(commit)[:8]}, which predates B')"
    if commit not in BPRIME_REFS:
        launch = ", ".join(ref[:8] for ref in sorted(BPRIME_REFS))
        return f"NOT COUNTED (trained from {str(commit)[:8]}, not B''s launch commit {launch})"
    return None


def unbound(stage: Path, steps: int, got: dict[str, object], task: str | None) -> tuple[str, bool] | None:
    """Why a report does not roll the stage's own archive and task at ``steps`` (None when it does).

    The flag is True when the report rolls something else (roll it again), False when the stage lacks the file.
    """
    for label, name, key in (
        ("checkpoint", f"stage1_{steps}_steps.zip", "checkpoint"),
        ("vecnormalize", f"stage1_vecnormalize_{steps}_steps.pkl", "normalization"),
    ):
        path = stage / "models" / name
        if not path.is_file():
            return f"no models/{name} in the stage to match it: copy the stage with its models/ folder", False
        own = hashlib.sha256(path.read_bytes()).hexdigest()
        rolled = str(got[key]).removeprefix("sha256:")
        if rolled != own:
            return f"its {label} is {rolled[:12]}, not the stage's {name} ({own[:12]}): roll that archive", True
    rolled = str(got["task"]).removeprefix("sha256:")
    if task is None or rolled != task.removeprefix("sha256:"):
        shown = "none" if task is None else task.removeprefix("sha256:")[:12]
        return f"it rolls task {rolled[:12]}, not the stage's task ({shown})", True
    return None


def lean_readout(stage: Path, delta: float = 0.0, strict: bool = False) -> tuple[bool | None, int | None]:
    """(verdict, onset step): FAIL on an onset before 1M; ok once LEAN_HOLD smoothed updates past 1M show none.

    The onset is the first smoothed update from which the smoothed gap stays above ``delta`` for LEAN_HOLD updates.
    ``strict`` (B') reads a probe holding any non-finite value as not reached.
    """
    probe = np.load(stage / "policy_probe.npz", allow_pickle=False)
    labels = [str(label) for label in probe["bank_labels"]]
    value, steps = probe["bank_value_now"], probe["update_timesteps"]
    statue = [i for i, label in enumerate(labels) if label == "statue"]
    lean = [i for i, label in enumerate(labels) if label == "ankle_minus_0.03"]
    if not statue or not lean:
        raise SystemExit(f"{stage}/policy_probe.npz has no statue / ankle_minus_0.03 bank rows: {sorted(set(labels))}")
    gap = value[:, lean].mean(axis=1) - value[:, statue].mean(axis=1)
    if strict and not np.isfinite(gap).all():
        return None, None
    smooth = np.convolve(gap, np.ones(LEAN_SMOOTH) / LEAN_SMOOTH, mode="valid")
    ends = steps[LEAN_SMOOTH - 1 :]  # smooth[i] is the mean of the updates ending at ends[i]
    onset = None
    for i in range(len(smooth) - LEAN_HOLD + 1):
        if (smooth[i : i + LEAN_HOLD] > delta).all():
            onset = int(ends[i])
            break
    if onset is not None and onset < ONE_M:
        return False, onset
    # Every window that could start before 1M must be complete: LEAN_HOLD smoothed values from the last such start.
    starts_before = int(np.searchsorted(ends, ONE_M))
    complete = starts_before > 0 and len(ends) >= starts_before - 1 + LEAN_HOLD
    return (True if complete else None), onset


def at_one_million(progress: dict[str, np.ndarray], key: str) -> tuple[float, int] | None:
    """The evaluation nearest 1M (None when none lies within 50k of it, or the value is not finite)."""
    steps = progress["timesteps"]
    index = int(np.argmin(np.abs(steps - ONE_M)))
    value = float(progress[key][index])
    if abs(int(steps[index]) - ONE_M) > 50_000 or not math.isfinite(value):
        return None
    return value, int(steps[index])


def ledger(stage: Path) -> list[tuple[float, str, float]]:
    with open(stage / "train_episodes.csv", newline="", encoding="utf-8") as handle:
        return [
            (float(row["timesteps"]), row["cause"], float(row["com_fore_aft_mean_m"] or "nan"))
            for row in csv.DictReader(handle)
        ]


def _shares(cell: str) -> list[float]:
    """A tuple cell as the panel writer writes it (``repr`` floats, ``nan`` for NaN): not JSON."""
    return [float(part) for part in cell.strip().strip("[]").split(",") if part.strip()]


def offline(report: Path, max_early: int = 0) -> dict[str, object]:
    """The offline bars of one archive's panel; ``max_early`` > 0 is B''s allowance of early-ended panel seeds."""
    with open(report / PANEL_CSV, newline="", encoding="utf-8") as handle:
        rows = [row for row in csv.DictReader(handle) if row["role"] == "policy"]
    seeds: dict[int, list[dict[str, str]]] = {}
    for row in rows:
        seeds.setdefault(int(row["panel_seed"]), []).append(row)
    pad_ok = duty_ok = duty_ok_stood = early = 0
    least_pad = math.inf
    for cells in seeds.values():
        pads = []
        for cell in cells:
            shares = _shares(cell["support_geom_share"])
            pad = min(shares[i] for i in PAD_INDICES) if len(shares) == 6 else math.nan
            pads.append(pad if math.isfinite(pad) else -math.inf)  # NaN: below every bar
        least_pad = min(least_pad, *pads)
        ended = any(cell["reached_horizon"] not in ("True", "true", "1") for cell in cells)
        pad_ok += min(pads) >= PAD_BAR and not (max_early and ended)  # B': an early-ended seed fails the pad bar
        duty = all(
            float(cell["min_support_geom_duty"]) >= 0.5 and float(cell["min_support_geom_coverage"]) >= 0.8
            for cell in cells
        )
        duty_ok += duty
        duty_ok_stood += duty and not ended
        early += ended
    n = len(seeds)
    starts = {row.get("seed_start") for row in rows}
    checkpoints = {row.get("checkpoint_sha256") for row in rows}
    normalizations = {row.get("normalization_sha256") for row in rows}
    tasks = {row.get("task_sha256") for row in rows}
    note = ""
    if n != PANEL_SEEDS:
        note = f"rolled on {n} seeds: roll the full {PANEL_SEEDS}-seed panel (leave --episodes at its default)"
    elif starts != {str(PANEL_START)}:
        note = f"rolled from seed {sorted(map(str, starts))}: roll the certification panel (seed {PANEL_START})"
    if max_early == 0:
        passed = pad_ok >= PAD_MIN_SEEDS and duty_ok == n and early == 0
    else:  # B': the duty and coverage bars on the seeds that reach the horizon
        passed = pad_ok >= PAD_MIN_SEEDS and duty_ok_stood == n - early and early <= max_early
    return {
        "seeds": n,
        "pad_ok": pad_ok,
        "least_pad": least_pad,
        "duty_ok": duty_ok,
        "duty_ok_stood": duty_ok_stood,
        "stood": n - early,
        "early": early,
        "checkpoint": next(iter(checkpoints)) if len(checkpoints) == 1 else "mixed",
        "normalization": next(iter(normalizations)) if len(normalizations) == 1 else "mixed",
        "task": next(iter(tasks)) if len(tasks) == 1 else "mixed",
        "note": note,
        "verdict": None if note else passed,
    }


def _least(value: object) -> str:
    return "nan" if value == -math.inf else f"{value:.3f}"


def _mark(ok: bool | None) -> str:
    return "ok" if ok else ("not reached" if ok is None else "FAIL")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("stage", type=Path, help="the run's 01_stance directory")
    parser.add_argument("--report-1m", type=Path, help="stance_gate_report.py --out-dir of the 1M archive")
    parser.add_argument("--report-2m", type=Path, help="stance_gate_report.py --out-dir of the 2M archive")
    parser.add_argument(
        "--screen",
        choices=("registered", "b-prime"),
        default="registered",
        help="the registered screen (default) or the amended screen B' (arm B, seeds 50 and 54)",
    )
    args = parser.parse_args(argv)
    bprime = args.screen == "b-prime"
    lean_delta = BPRIME_LEAN_DELTA if bprime else 0.0
    max_early = BPRIME_MAX_EARLY if bprime else 0
    missing = [name for name in STAGE_FILES if not (args.stage / name).is_file()]
    for name, report in (("--report-1m", args.report_1m), ("--report-2m", args.report_2m)):
        if report is not None and not (report / PANEL_CSV).is_file():
            missing.append(f"{name} {report}/{PANEL_CSV} (not a stance_gate_report.py --out-dir?)")
    if missing:
        print("missing: " + "; ".join(missing) + " -- copy the whole 01_stance directory from Drive", file=sys.stderr)
        return 2
    verdicts: list[bool | None] = []

    arm, arm_line = arm_of(args.stage)
    run = recorded(args.stage)
    print(f"run trained              {arm_line}, seed {run['seed']}")
    if bprime:
        judge = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:12]
        print(f"screen                   B' (trained from {str(run['commit'])[:8]!a}; judge sha256 {judge})")
    ok, onset = lean_readout(args.stage, lean_delta, strict=bprime)
    verdicts.append(ok)
    if bprime:
        print(
            f"critic lean > {BPRIME_LEAN_DELTA} onset {onset!s:>10}   control 237568 / 278528   "
            f"FAIL before 1M        {_mark(ok)}"
        )
    else:
        print(f"critic lean onset        {onset!s:>10}   control 139264 / 172032   FAIL before 1M        {_mark(ok)}")

    progress = dict(np.load(args.stage / "gate_progress.npz", allow_pickle=False))
    hip = at_one_million(progress, "leg_dc_l_r_mean_hip_pitch_deg")
    mean = at_one_million(progress, "leg_dc_l_r_mean_ankle_deg")
    diff = at_one_million(progress, "leg_dc_l_minus_r_ankle_deg")
    ankle = None if mean is None or diff is None else (min(mean[0] + diff[0] / 2, mean[0] - diff[0] / 2), mean[1])
    for name, got, control, bar, worse in (
        ("hip pitch DC at 1M", hip, "6.16 / 6.05", f"FAIL above {HIP_BAR_DEG:+.1f}", lambda v: v > HIP_BAR_DEG),
        (
            "worse ankle DC at 1M",
            ankle,
            "-2.68 / -3.08",
            f"FAIL below {ANKLE_BAR_DEG:+.1f}",
            lambda v: v < ANKLE_BAR_DEG,
        ),
    ):
        ok = None if got is None else not worse(got[0])
        verdicts.append(ok)
        shown = "-" if got is None else f"{got[0]:.2f}"
        print(f"{name:<24} {shown:>10}   control {control:<17} {bar:<21} {_mark(ok)}")

    rows = ledger(args.stage)
    last = max((step for step, _, _ in rows), default=0.0)
    com = [value for step, cause, value in rows if cause == "truncated" and 500_000 <= step < ONE_M]
    com = [value for value in com if math.isfinite(value)]
    median = float(np.median(com)) if com else math.nan
    ok = None if last < ONE_M or not com else median <= COM_BAR_M
    verdicts.append(ok)
    print(
        f"com fore-aft 0.5-1M      {median:>10.3f}   control 0.084 / 0.092     "
        f"FAIL above {COM_BAR_M} (n={len(com)})  {_mark(ok)}"
    )
    for start, end, bar in FALL_BARS:
        causes = [cause for step, cause, _ in rows if start <= step < end]
        share = float(np.mean([cause != "truncated" for cause in causes])) if causes else math.nan
        ok = None if last < end - 50_000 or not causes else share <= bar
        verdicts.append(ok)
        print(
            f"training falls {start / 1e6:.1f}-{end / 1e6:.0f}M  {100 * share:>9.1f}%   control "
            f"{'18.7 / 16.7' if end == ONE_M else '7.8 / 6.4':<17} FAIL above {100 * bar:.1f}%      {_mark(ok)}"
        )

    reports = {}
    reroll = False
    for name, report in (("1M", args.report_1m), ("2M", args.report_2m)):
        if report is None:
            verdicts.append(None)
            print(f"offline {name}: not given")
            continue
        got = offline(report, max_early)
        if bprime and got["verdict"] is not None:  # B': the report must roll this stage's own archive and task
            problem = unbound(args.stage, ONE_M if name == "1M" else TWO_M, got, run["task"])  # type: ignore[arg-type]
            if problem is not None:
                got["verdict"], got["note"] = None, problem[0]
                reroll = reroll or problem[1]
        reports[name] = got
        duty_line = (
            f"duty+coverage {got['duty_ok_stood']}/{got['stood']} seeds that stood, "
            f"early ends {got['early']} (at most {max_early})"
            if bprime
            else f"duty+coverage {got['duty_ok']}/{got['seeds']}, early ends {got['early']}"
        )
        print(
            f"offline {name}: pad >= {PAD_BAR} on {got['pad_ok']}/{got['seeds']} seeds (least {_least(got['least_pad'])}),"
            f" {duty_line}   {_mark(got['verdict'])}"
            f"   [checkpoint {str(got['checkpoint']).removeprefix('sha256:')[:12]}]"
            + (f"\n    {got['note']}" if got["note"] else "")
        )
        verdicts.append(got["verdict"])  # type: ignore[arg-type]
    if len(reports) == 2 and reports["1M"]["checkpoint"] == reports["2M"]["checkpoint"]:
        verdicts.append(None)
        print("    the 1M and 2M reports roll the same checkpoint: roll each archive")

    if arm is not None and arm not in SCREEN_ARMS:
        verdict = "NOT A SCREEN RUN"
    elif bprime and bprime_standing(arm, run) is not None:
        verdict = str(bprime_standing(arm, run))
    elif any(v is False for v in verdicts):
        verdict = "FAIL"
    elif reroll:
        verdict = "INCOMPLETE (an offline report does not roll this stage's archive: roll it again)"
    elif any(v is None for v in verdicts):
        verdict = "INCOMPLETE (nothing failed yet)"
    else:
        verdict = "PASS"
    if arm is None and verdict == "PASS":
        verdict = "PASS (arm unverified: no stage_config.json)"
    print(f"seed verdict: {verdict}")
    return 0 if verdict == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
