"""Supporting, written 28 Nov 2026 after the candidate experiments (D59): H2 of ``rl/analysis/hardware_readings.py``
(E2(a)'s speed check at r = 1.0, extended to every leg drive, the four hip rolls included) for the four fore128
policies, read from E1's own episode logs with the tool's ``speed_reading`` (the frozen
``sim/candidate_checks.speed_check``). E2(a)'s stored files keep the hip pitch and knee drives only (prereg item 13),
so the hip rolls' figures that the own-sensors pre-registration's addendum puts beside its H2 come from here.
DESK on SIMULATION logs; nothing is measured, and nothing here is a verdict.

E1's raw episode logs are in the working session's scratch folder (``candidate_checks.CAND_SCRATCH``, set by
``TRIKE_SCRATCH``), which is not durable storage; the sha256 of every log read is recorded in the output, so the figures
can be checked against a copy. Writes ``fore128_speeds_every_drive.json`` beside this file. Run (a few seconds):
  python <repo>/hardware/triceratops_build/sim/results/candidates_2026-11-28/h2_every_drive/fore128_speeds_every_drive.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
BUILD = HERE.parents[3]
sys.path.insert(0, str(BUILD / "rl" / "analysis"))
import hardware_readings as H  # noqa: E402

C = H.C
E1RAW = C.CAND_SCRATCH / "E1" / "episodes"


def main() -> int:
    out = {"what": "H2 (E2(a)'s speed check at r = 1.0, every leg drive) of the four fore128 policies, from E1's raw "
                   "episode logs, with rl/analysis/hardware_readings.py speed_reading",
           "evidence": "DESK on SIMULATION logs (MuJoCo 3.10.0 episodes of E1, drive speeds every 1 ms; 99th "
                       "percentile and peak by arithmetic); supporting, after E2(a)'s result; not a verdict",
           "date": time.strftime("%Y-%m-%d", time.gmtime()),
           "lines": {"p99_rpm": C.CAP_RPM, "peak_rpm": C.PEAK_FACTOR * C.CAP_RPM},
           "tool_sha256": C.sha256_file(H.HERE), "candidate_checks_sha256": C.sha256_file(C.HERE / "candidate_checks.py"),
           "script_sha256": C.sha256_file(Path(__file__)),
           "e1_raw_logs": "E1/episodes in the session's scratch folder (not durable); sha256 per log below",
           "policies": {}, "log_sha256": {}}
    for pol in C.E1_POLICIES:
        logs = []
        for blk, seeds in C.E1_BLOCKS.items():
            for cond in H.SPEED_CONDITIONS:
                for s in seeds:
                    npz, js = E1RAW / f"{pol}__{cond}__{s}.npz", E1RAW / f"{pol}__{cond}__{s}.json"
                    z, m = np.load(npz), json.loads(js.read_text())
                    out["log_sha256"][npz.name] = C.sha256_file(npz)
                    logs.append({"condition": cond, "block": blk, "seed": s, "fell": m["fell"],
                                 "unstable": m["unstable"], "actuators": m["actuators"], "rpm_hist": z["rpm_hist"],
                                 "rpm_peak": z["rpm_peak"], "rpm_bin": float(z["rpm_bin"])})
        r = H.speed_reading(logs)
        out["policies"][pol] = {}
        for b, v in r["blocks"].items():
            dr = v["drives"]
            out["policies"][pol][b] = {
                "worst_p99": v["worst_p99"], "worst_peak": v["worst_peak"], "pass": v["pass_every_drive"],
                "roll_worst_p99": max((d["p99_rpm"], a) for a, d in dr.items() if a.endswith("_roll")),
                "roll_worst_peak": max((d["peak_rpm"], a) for a, d in dr.items() if a.endswith("_roll")),
                "failing": [a for a, d in dr.items() if not (d["p99_pass"] and d["peak_pass"])],
                "largest_r_pitch_knee": min((d["largest_r_the_check_allows"], a) for a, d in dr.items()
                                            if not a.endswith("_roll")),
                "unstable_episodes": v["unstable_episodes"], "falls_in_these_episodes": v["falls_in_these_episodes"],
                "drives": {a: {"p99_rpm": d["p99_rpm"], "peak_rpm": d["peak_rpm"]} for a, d in dr.items()}}
        print(pol, {b: (v["worst_p99"], v["worst_peak"], v["roll_worst_p99"], v["roll_worst_peak"])
                    for b, v in out["policies"][pol].items()})
    (HERE / "fore128_speeds_every_drive.json").write_text(json.dumps(out, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
