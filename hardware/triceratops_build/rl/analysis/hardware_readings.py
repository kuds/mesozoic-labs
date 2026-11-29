"""Three hardware readings of ONE trained policy on the adopted 60 cm model, each computed exactly as the candidate
experiments of 28 Nov 2026 computed it (``design/PREREG_CANDIDATES_2026_11_28.md``; results
``design/CANDIDATES_2026_11_28.md``). Readings, not verdicts on any run: a pre-registration says how it uses them.
Nothing is measured: SIMULATION (MuJoCo 3.10.0 episodes of the build's env) and DESK (the build's thermal model,
geometry and arithmetic on simulated logs). Every number comes from the frozen shared code ``sim/candidate_checks.py``
(sha256 008aa308debdf1b6..., checked before anything runs) and the build tools it calls; this file only runs the
episodes and courses E1-E3 ran, on the given policy, and tabulates them.

- **H1, heat (E3's per-policy heat rule):** two demo courses, seed0 700000 and 710000 (``rl/demo_course.py`` ``run``,
  its default loop: 90 s walking at a 0.25 m/s command and 30 s standing, for one pack's minutes; segments of 20 s,
  10 ms delay, noise on, randomisation off, flat floor), read in a 35 C room by ``candidate_checks.policy_heat``:
  C1, the hottest winding over the demo (method A: each drive fitted at the 25 C rating room, then run in the 35 C
  room; 8 min time constant, 4 and 15 min beside), against 90 C; C2, the worst drive's loop RMS over its continuous
  rating (X4-36-L 7.5 N m, X6-60 12 N m, drive side), against 0.80. E3's rule is met when both hold on both
  courses; a course with a fallen segment does not meet it (E3's reading (i)). DESK on SIMULATED torques.
- **H2, drive speed (E2(a)'s speed check, today's drives, r = 1.0, every leg drive):** each drive's 99th-percentile
  and peak speed (rpm) from 1 ms histograms of the walk at 0.25 m/s and standing, weighted 0.75 / 0.25 as the loop,
  the four episodes of each seed block (700000-700003, 710000-710003) pooled, against 83 rpm and 91.3 rpm
  (``candidate_checks.speed_check``); walking at 0.15 m/s beside. E2(a) read the reduced drives only; at r = 1.0 the
  same function on all 12 gives its figures for the eight hip pitch and knee drives exactly, and the hip rolls too.
  The 83 rpm line is applied to the X6-60 fore elbows as well, stricter than their own 108 rpm (E2, prereg item 6).
  DESK on SIMULATION logs.
- **H3, clash logging (E1):** the 16 leg joint angles every 10 ms over E1's 56 episodes (walk 0.25 and 0.15 m/s,
  stand, sideways pushes of 0.5 and 1.0 m/s each way at the 0.25 m/s command; seeds 700000-700003 and
  710000-710003), the clearance of clash #9 (front and hind leg of a side, both sides) and #10 (the two hind legs) at
  every pose (``candidate_checks.ClashGeometry``, capped at 50 mm as E1), the share of poses under 0 mm and under
  5 mm, and every candidate stop's clip share and least clearance after it (``evaluate_stop``, ``coupled_limit``;
  E1's ACCEPTABLE: least >= 5 mm and at most 1 % clipped, here on this one controller). Beside it (supporting; E1
  added it after a result): the containing-capsule lower bound on the clearance beyond the cap. SIMULATION logs,
  DESK geometry.

The policy loads only through the robustness sweep's loaders (``gait_pipe1.load_obs_stats``, a restricted unpickler;
``gait_pipe1.build_policy``, ``torch.load(weights_only=True)``), as E1-E3 did. Its run record (``run_record.json``,
by default beside the zip or one folder up) gives the env config, the network and log std; the record must name the
adopted model, ``sim/generated/trike60_C_closed_capsule_fore128.xml``. One process; about 7-8 minutes per
policy (433-442 s for fore128-s0 and -s3, 28 Nov 2026).

The env is ``rl/trike_env.py``, or the copy in the folder ``TRIKE_ENV_DIR`` names (an export of the run commit's
``rl/``, as the pre-registrations' "How it is measured" allows), imported the way the sweep's loaders import it on
either command line; its path and sha256 are recorded, and the tool refuses if another ``trike_env`` was already
loaded. Only the env comes from an export: the measuring code (this file, the frozen code, the demo course, the gait
report helpers and the thermal model) and the models (``sim/generated``) are always the tree's, and the file each
module was loaded from is recorded. The demo course and the thermal, power and load models are imported from the tree
when this file is imported, before the sweep's loaders put an export first on ``sys.path``, so the order of the
command line does not matter; ``gait_report`` and ``gait_core`` are found in the tree's ``rl/analytics/`` (an
export's ``demo_course.py`` is never imported, so nothing puts the export's ``analytics/`` on ``sys.path``). Every
module the tool names (``LOADED_MODULES``) other than the env (``trike_env``, ``environments.shared.*``) is checked
to come from this build tree, and no module but ``trike_env`` from the export, before the episodes and the courses
run and again before the outputs are written; the tool refuses otherwise, with no readings written. A steering env
imports the repository's shared command code (``environments/shared/``), so its export holds that folder beside
``hardware/triceratops_build/rl/`` (``git archive <commit> hardware/triceratops_build/rl environments/shared``). The
commit, the tree state and the files' sha256 are read before anything runs and again at the end; a difference is
flagged in the outputs.

Usage, with <repo> the checkout (at the run commit, or the commit that holds this tool with ``TRIKE_ENV_DIR`` set);
run it from a scratch working directory, since MuJoCo writes MUJOCO_LOG.TXT there:
  python <repo>/hardware/triceratops_build/rl/analysis/hardware_readings.py --zip Z --vecnormalize P --out DIR
         [--run-record R] [--label NAME] [--readings H1,H2,H3] [--save-logs]
  python <repo>/hardware/triceratops_build/rl/analysis/hardware_readings.py --ckpt-dir DIR --out OUT   (the newest pair)
Writes OUT/hardware_readings.json, OUT/hardware_readings.md and the two demo courses (demo_course_seed<seed0>.json);
with --save-logs also each episode's log (OUT/logs/*.npz). Exit 0 when the readings are written, 2 on a refusal (no
readings written).
"""

from __future__ import annotations

import os

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
os.environ.setdefault("MUJOCO_GL", "disable")

import argparse  # noqa: E402
import importlib  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import re  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

HERE = Path(__file__).resolve()
BUILD = HERE.parents[2]
for _p in (BUILD / "sim", BUILD / "rl"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import candidate_checks as C  # noqa: E402  (puts rl/, rl/analysis/, rl/robustness/, walk/, design/ on sys.path)

# The measuring code in rl/ that the readings import later (the demo course; the thermal, power and load models),
# imported from the tree now (the tree's rl/ first on sys.path while they import), before the sweep's loaders
# (gait_pipe1) put a TRIKE_ENV_DIR export first on sys.path, whatever the command line or the caller. gait_report and
# gait_core are not imported here: gait_core puts the tree's repository root on sys.path and imports
# environments.shared at once, which would make a steering export's env use the tree's shared command code; they are
# found in the tree's rl/analytics/ when the demo course runs, and checked (``check_measuring_code``).
MEASURING_MODULES = ("demo_course", "telemetry.thermal", "telemetry.power", "telemetry.loads")
sys.path.insert(0, str(BUILD / "rl"))
try:
    for _name in MEASURING_MODULES:
        importlib.import_module(_name)
finally:
    sys.path.remove(str(BUILD / "rl"))       # the first occurrence: the one inserted here
# The build modules the readings use, whose files are recorded; all but the env (trike_env, environments.shared.*)
# must come from this build tree (``modules_not_from_tree``).
LOADED_MODULES = ("trike_env", "gait_pipe1", "sweep", "demo_course", "gait_report", "gait_core", "gait_metrics",
                  "telemetry.thermal", "telemetry.power", "telemetry.loads", "thermal_ambient", "form_factor_study",
                  "check_packaging60", "candidate_checks", "environments.shared.command_frame",
                  "environments.shared.direction_commands")

FROZEN_SHA16 = "008aa308debdf1b6"          # sim/candidate_checks.py as E1-E5 ran it (prereg section 0)
CANDIDATES = BUILD / "sim" / "results" / "candidates_2026-11-28"
LOOP = [("walk_0.25", 90.0), ("stand", 30.0)]   # E3's loop (runners/E3/run_e3.py LOOP), demo_course.py's default
HEAT_SEEDS = (700000, 710000)                    # E3's two courses (prereg section 3 item 7)
SPEED_CONDITIONS = ("walk_0.25", "stand", "walk_0.15")
SPEED_WEIGHTS = {"walk_0.25": 0.75, "stand": 0.25}   # the loop's 90 s walking and 30 s standing
READINGS = ("H1", "H2", "H3")
PAIR_RE = re.compile(r"(?:.*_)?(\d+)_steps\.(?:zip|pkl)")
EVIDENCE = {
    "H1": "DESK on SIMULATED torques: the build's thermal model (rl/telemetry/thermal.py via "
          "rl/analysis/thermal_ambient.py, method A, a 35 C room, open air, no shell) on drive torques from "
          "rl/demo_course.py segments (MuJoCo 3.10.0); segment speeds and falls are SIMULATION",
    "H2": "DESK on SIMULATION logs: drive speeds logged every 1 ms in MuJoCo 3.10.0 episodes of the build's env; the "
          "99th percentile and the peak by arithmetic",
    "H3": "SIMULATION logs (MuJoCo 3.10.0: the 16 leg joint angles every 10 ms); DESK geometry "
          "(sim/check_packaging60.py's parts through candidate_checks.ClashGeometry)",
}
NOT_A_VERDICT = ("Readings, not verdicts on the run: what a reading decides is for the pre-registration that names it. "
                 "Nothing is adopted.")


class Refusal(Exception):
    """A check did not hold; no readings are written. The checks run before anything runs; the measuring-code check
    (``check_measuring_code``) runs again before each phase, after the courses and before the outputs are written."""


def jdump(x) -> str:
    def default(o):
        if hasattr(o, "tolist"):
            return o.tolist()
        if isinstance(o, Path):
            return str(o)
        return str(o)
    return json.dumps(x, indent=1, default=default) + "\n"


# ================================================================================================== the policy files
def check_frozen_code() -> str:
    got = C.sha256_file(C.HERE / "candidate_checks.py")
    if got[:16] != FROZEN_SHA16:
        raise Refusal(f"sim/candidate_checks.py sha256 {got[:16]} differs from the frozen {FROZEN_SHA16}: the "
                      "readings would not be computed as E1-E3 computed them")
    return got


def modules_not_from_tree() -> list:
    """The loaded modules that break "only the env comes from the export", as "name (path)": a module of
    ``LOADED_MODULES`` other than the env (``trike_env``, ``environments.shared.*``) whose file is outside this build
    tree or inside the ``TRIKE_ENV_DIR`` folder, and any other loaded module but ``trike_env`` whose file is inside
    that folder. Empty when the measuring code is all this tool's commit's."""
    build = BUILD.resolve()
    want = os.environ.get("TRIKE_ENV_DIR")
    export = Path(want).resolve() if want else None
    if export is not None and export == (BUILD / "rl").resolve():
        export = None                                   # TRIKE_ENV_DIR naming the tree's own rl/
    out = {}
    for name, mod in list(sys.modules.items()):
        f = getattr(mod, "__file__", None)
        if not f or name == "trike_env":
            continue
        p = Path(f).resolve()
        named = name in LOADED_MODULES and not name.startswith("environments.")
        if (named and not p.is_relative_to(build)) or (export is not None and p.is_relative_to(export)):
            out[name] = f"{name} ({_rel(p)})"
    return sorted(out.values())


def check_measuring_code(when: str) -> None:
    """Refuse (``Refusal``, no readings written) if ``modules_not_from_tree`` is not empty; ``when`` says at which
    point."""
    bad = modules_not_from_tree()
    if bad:
        raise Refusal(f"{when}, measuring code was loaded from outside this build tree or from the TRIKE_ENV_DIR export "
                      f"(only the env may come from it): {'; '.join(bad)}; the readings would not be computed with "
                      "this tool's code; run the tool in a fresh process")


def env_module():
    """The env module every reading uses: ``rl/trike_env.py``, or the copy in the folder ``TRIKE_ENV_DIR`` names (an
    export of the run commit's ``rl/``). It is imported as the sweep's loaders import it (``gait_pipe1`` puts that
    folder first on ``sys.path`` and imports ``trike_env`` from it), so the episodes, the demo courses and the loaders
    share one env. Only the env comes from the export: the measuring code in ``rl/`` that the readings call
    (``MEASURING_MODULES``: the demo course and the thermal, power and load models) was imported from the tree when
    this file was imported, so it is this tool's commit's whatever the command line, as E1-E3 read the fore128
    policies with the tree's code. Refused if ``trike_env`` was already imported from another folder, or measuring
    code from outside the tree (``check_measuring_code``): the readings would then not run on the env and code
    named."""
    want = os.environ.get("TRIKE_ENV_DIR")
    te = C._sweep().G.trike_env
    want_dir = Path(want).resolve() if want else (BUILD / "rl").resolve()
    got_dir = Path(te.__file__).resolve().parent
    if got_dir != want_dir:
        raise Refusal(f"trike_env was loaded from {got_dir}, not from {want_dir}"
                      f"{' (TRIKE_ENV_DIR)' if want else ' (the tree, TRIKE_ENV_DIR unset)'}: the readings would not run "
                      "on the env named; run the tool in a fresh process")
    check_measuring_code("before these episodes or courses ran")
    return te


def loop_walk_mps(loop=None) -> float:
    """The command of the loop's walking segment (its first), from ``demo_course.SEGMENTS``: the heat loop's walking
    speed that the outputs state."""
    import demo_course
    return float(demo_course.SEGMENTS[(LOOP if loop is None else loop)[0][0]])


def find_run_record(zip_path: Path) -> Path:
    for p in (zip_path.parent / "run_record.json", zip_path.parent.parent / "run_record.json"):
        if p.exists():
            return p
    raise Refusal(f"no run_record.json beside {zip_path.name} or one folder up (give --run-record)")


def load_bundle(zip_path, pkl_path, record_path=None) -> dict:
    """The policy's files, their sha256 and the run record's settings, after the checks (nothing is loaded from the
    zip or the pickle here): the pair's step counts agree, the record has an env config, a network and a log std,
    and its model is the adopted one."""
    zp, pk = Path(zip_path), Path(pkl_path)
    for p in (zp, pk):
        if not p.is_file():
            raise Refusal(f"{p} is not a file")
    steps = [PAIR_RE.fullmatch(p.name) for p in (zp, pk)]
    if all(steps) and steps[0].group(1) != steps[1].group(1):
        raise Refusal(f"{zp.name} and {pk.name} are not a pair: their step counts differ")
    rp = Path(record_path) if record_path is not None else find_run_record(zp)
    rec = json.loads(rp.read_text())
    st = rec.get("settings", {})
    for k in ("env_config", "net", "log_std_init"):
        if k not in st:
            raise Refusal(f"{rp.name}: settings.{k} missing")
    ec = dict(st["env_config"])
    model = Path(ec.get("model_path", "")).name
    if model != C.MODEL.name:
        raise Refusal(f"{rp.name} names the model {model or '(none)'}; these readings are defined on the adopted model "
                      f"{C.MODEL.name}")
    return {"zip": zp, "pkl": pk, "record": rp, "env_config": ec, "net": list(st["net"]),
            "log_std_init": float(st["log_std_init"]), "zip_sha256": C.sha256_file(zp),
            "vecnormalize_sha256": C.sha256_file(pk), "run_record_sha256": C.sha256_file(rp),
            "steps": int(steps[0].group(1)) if steps[0] else None, "run_seed": st.get("seed")}


def build_policy(bundle: dict, env):
    """(obs statistics, policy) through the sweep's loaders, as candidate_checks.load_policy (which also checks a
    stored sweep's sha256, which a new policy does not have; this file records the sha256 instead)."""
    G = C._sweep().G
    stats = G.load_obs_stats(bundle["pkl"])
    if stats[0].shape != env.observation_space.shape:
        raise Refusal(f"the VecNormalize statistics have {stats[0].shape[0]} inputs, the run record's env "
                      f"{env.observation_space.shape[0]}")
    return stats, G.build_policy(env, bundle["zip"], bundle["net"], bundle["log_std_init"])


# ======================================================================================================= simulation
def run_episodes(bundle: dict, conditions=tuple(C.POLICY_CONDITIONS), blocks=None, seconds=None, log_dir=None,
                 progress=print) -> list:
    """E1's episodes (and so E2(a)'s B1 episodes) of this policy: the sweep's measuring env on the run record's config
    (``policy_env_config``: flat floor, randomisation off, noise as recorded, the adopted model at 1 ms), each through
    ``policy_episode`` at the condition's sweep point with the 10 ms delay, with a ``StepLogger``. ``seconds``
    shortens the episodes (tests only; the readings use the record's 20 s)."""
    blocks = C.E1_BLOCKS if blocks is None else blocks
    env_module()
    cfg = C.policy_env_config(bundle["env_config"], C.MODEL, physics_dt=0.001)
    if seconds is not None:
        cfg = cfg.replace(episode_seconds=float(seconds))
    env = C.make_env(cfg)
    stats, policy = build_policy(bundle, env)
    logs = []
    for cond in conditions:
        for blk, seeds in blocks.items():
            for s in seeds:
                t0 = time.time()
                lg = C.StepLogger(env)
                rec = C.policy_episode(env, s, cond, policy=policy, stats=stats, hooks=(lg,))
                res = lg.result()
                row = {"condition": cond, "block": blk, "seed": int(s), "fell": bool(rec["fell"]),
                       "termination": rec["termination"], "unstable": bool(rec["unstable"]),
                       "forward_speed_mps": rec.get("forward_speed_mps"), "t_end_s": rec.get("t_end_s"),
                       "delay_steps": rec["delay_steps"], "physics_dt": rec["physics_dt"],
                       "n_poses": int(len(res["t"])), "q_nonfinite_dropped": res["q_nonfinite_dropped"],
                       "window_samples": int(res["window_samples"]), "wall_s": round(time.time() - t0, 2),
                       "actuators": res["actuators"], "q": res["q"], "t": res["t"], "rpm_hist": res["rpm_hist"],
                       "rpm_peak": res["rpm_peak"], "rpm_bin": res["rpm_bin"]}
                if log_dir is not None:
                    Path(log_dir).mkdir(parents=True, exist_ok=True)
                    np.savez_compressed(Path(log_dir) / f"{cond}__{s}.npz", t=res["t"], q=res["q"],
                                        sq_motor=res["sq_motor"], sq_brake=res["sq_brake"], drive_sq=res["drive_sq"],
                                        rpm_hist=res["rpm_hist"].astype(np.int32), rpm_peak=res["rpm_peak"],
                                        rpm_bin=np.float64(res["rpm_bin"]))
                logs.append(row)
                progress(f"episode {cond} {s}: {'FELL ' + row['termination'] if row['fell'] else 'ok'} "
                         f"v={row['forward_speed_mps']} {row['wall_s']:.1f}s")
    return logs


def run_courses(bundle: dict, seeds=HEAT_SEEDS, segment_s=20.0, minutes=None, progress=print) -> dict:
    """E3's demo courses of this policy: ``demo_course.run`` with the default loop, the walker built as
    ``candidate_checks.demo_make`` builds it (the run's config on the flat floor, randomisation off, noise on, 10 ms
    delay; the policy through the sweep's loaders) at the default room (25 C, E3's reading (ii)); the heat is read at
    35 C afterwards. The model is the tree's adopted model (``candidate_checks.MODEL``, the file ``demo_make`` reads in
    the tree; a ``TRIKE_ENV_DIR`` export has no ``sim/``). Each course records the delay each segment's env actually
    ran with (``_delay_steps_used``, physics steps of 1 ms). ``segment_s`` and ``minutes`` (default: one pack) shorten
    the segments and the demo (tests only)."""
    te = env_module()
    import demo_course
    ec = bundle["env_config"]
    cfg = te.flat_floor(te.TrikeEnvConfig.from_dict({**ec, "model_path": str(C.MODEL)}))
    cfg = cfg.replace(domain_randomization=False, observation_noise=True, delay_steps_fixed=10)
    act = C.policy_act(*build_policy(bundle, te.TrikeEnv(cfg)))
    made = []

    def make(command):
        env = te.TrikeEnv(cfg)
        made.append(env)
        return env, act

    out = {}
    for s0 in seeds:
        t0 = time.time()
        made.clear()
        res = demo_course.run(make, f"policy {bundle['zip'].name} (sweep loaders)", LOOP, minutes, int(s0),
                              segment_s=segment_s)
        res["_wall_s"] = round(time.time() - t0, 1)
        res["_delay_steps_used"] = [int(e.delay_steps) for e in made]
        res["_physics_dt_s"] = sorted({float(e.physics_dt) for e in made})
        out[int(s0)] = res
        progress(f"demo course seed0 {s0}: valid={res['valid']} minutes={res['minutes']} {res['_wall_s']}s")
    return out


# ========================================================================================================= readings
def heat_reading(courses: dict) -> dict:
    """H1 on demo courses {seed0: demo_course result}, by E3's ``course_row`` and rule (runners/E3/run_e3.py).
    A course run on a loop other than ``LOOP`` (its own ``loop`` field) is refused (ValueError): the loop's walking
    speed the reading states is ``LOOP``'s, and E3's C2 weights 90 s walking and 30 s standing."""
    want_loop = [[n, float(t)] for n, t in LOOP]
    for s0, d in courses.items():
        got_loop = [[n, float(t)] for n, t in d.get("loop", [])]
        if got_loop != want_loop:
            raise ValueError(f"the course of seed0 {s0} was run on the loop {got_loop}, not E3's {want_loop}: H1 is not "
                             "read on it")
    walk_seg = LOOP[0][0]
    rows = {}
    for s0, d in sorted(courses.items()):
        segs = d["segments"]
        base = {"seed0": int(s0), "valid": bool(d["valid"]), "fallen_segments": list(d["fallen_segments"]),
                "minutes": d["minutes"], "segment_speed_mps": {k: s.get("speed_mps") for k, s in segs.items()},
                "segment_fell": {k: bool(s["fell"]) for k, s in segs.items()},
                "segment_termination": {k: s.get("termination") for k, s in segs.items()},
                "unstable_segments": [k for k, s in segs.items() if s.get("termination") == C.UNSTABLE],
                "delay_steps_used": d.get("_delay_steps_used")}
        if not (all(s.get("measured") for s in segs.values()) and d["minutes"] is not None):
            rows[str(s0)] = {**base, "measured": False, "meets_on_course": False,
                             "why_not": "a segment fell before the measuring window: no heat figure (E3 reading (i))"}
            continue
        h = C.policy_heat(d)
        joints = segs["stand"]["joints"]
        walk = np.sqrt(np.asarray(segs[walk_seg]["tau_drive_sq_mean"], dtype=float))
        stand = np.sqrt(np.asarray(segs["stand"]["tau_drive_sq_mean"], dtype=float))
        meets = bool(h["MEETS"] and d["valid"])
        rows[str(s0)] = {
            **base, "measured": True, "C1_c": h["C1_c"], "C1_joint": h["C1_joint"], "C1_by_tc_c": h["C1_by_tc_c"],
            "C1_pass": h["C1_pass"], "C2": h["C2"], "C2_joint": h["C2_joint"], "C2_pass": h["C2_pass"],
            "deciding": h["deciding"], "even_split_C2": h["even_split_C2"], "even_split_C1_c": h["even_split_C1_c"],
            "meets_on_course": meets,
            "why_not": None if meets else ("fallen segment (E3 reading (i))" if h["MEETS"] else ", ".join(
                x for x, ok in (("C1", h["C1_pass"]), ("C2", h["C2_pass"])) if not ok) + " over the line"),
            "per_drive": [{"joint": j, "drive": C.drive_of(j), "continuous_nm": C.THERMAL_EQ_NM[C.drive_of(j)],
                           "loop_rms_over_continuous": h["loop_ratio"][j],
                           "hottest_winding_c_35c_8min": h["peak_c_8min"][j], "walk_rms_nm": float(walk[i]),
                           "stand_rms_nm": float(stand[i])} for i, j in enumerate(joints)]}
    measured = [r for r in rows.values() if r["measured"]]
    return {"rule": "E3: C1 (hottest winding over the demo, 8 min time constant, method A, 35 C room) <= 90 C and C2 "
                    "(worst drive's loop RMS over its continuous rating; X4-36-L 7.5 N m, X6-60 12 N m, drive side) "
                    "<= 0.80 on BOTH demo courses; a course with a fallen segment does not meet it",
            "evidence": EVIDENCE["H1"],
            "loop": {"segments": want_loop, "walk_segment": walk_seg, "walk_command_mps": loop_walk_mps(),
                     "walk_s": LOOP[0][1], "stand_s": LOOP[1][1],
                     "minutes": "one pack's runtime on the loop", "room_c": C.ROOM_C, "method": "A",
                     "time_constant_s": C.SCORED_TC_S},
            "lines": {"C1_c": C.C1_LIMIT_C, "C2": C.C2_LIMIT}, "courses": rows,
            "worst_C1_c": max((r["C1_c"] for r in measured), default=None),
            "worst_C2": max((r["C2"] for r in measured), default=None),
            "e3_rule_met_on_both_courses": bool(len(rows) == len(HEAT_SEEDS) and
                                                all(r["meets_on_course"] for r in rows.values()))}


def speed_reading(logs: list) -> dict:
    """H2 on E1-style episode logs (``run_episodes``): per seed block, each of the 12 leg drives' p99 and peak speed
    (rpm) at r = 1.0, walking 0.25 m/s and standing weighted 0.75 / 0.25 with the block's episodes pooled
    (``candidate_checks.speed_check``, as runners/E2/e2_run.py ``cmd_desk``); walking 0.15 m/s beside. A block with an
    episode that ended "unstable_simulation" (a harness failure, not a fall) is not read: E2(a) took no speed from
    such a block (``cmd_desk`` asserts there is none, over all three conditions), so it has no figures here, only
    the episodes listed."""
    acts = logs[0]["actuators"]
    rpm_bin = float(logs[0]["rpm_bin"])
    for lg in logs:
        if list(lg["actuators"]) != list(acts) or float(lg["rpm_bin"]) != rpm_bin:
            raise ValueError("the logs do not share one drive order and bin")
    ones = np.ones(len(acts))
    blocks = {}
    for blk in sorted({lg["block"] for lg in logs}):
        sel = {c: [lg for lg in logs if lg["block"] == blk and lg["condition"] == c] for c in SPEED_CONDITIONS}
        if not sel["walk_0.25"] or not sel["stand"]:
            continue
        seeds = sorted({lg["seed"] for c in SPEED_WEIGHTS for lg in sel[c]})
        falls = [f"{lg['condition']} {lg['seed']}" for c in SPEED_WEIGHTS for lg in sel[c] if lg["fell"]]
        unstable = [f"{lg['condition']} {lg['seed']}" for c in SPEED_CONDITIONS for lg in sel[c] if lg.get("unstable")]
        if unstable:
            blocks[blk] = {"read": False, "why_not": "an episode ended \"unstable_simulation\" (a harness failure, not "
                                                     "a fall): E2(a) reads no speed from such a block",
                           "seeds": seeds, "unstable_episodes": unstable, "falls_in_these_episodes": falls,
                           "pass_every_drive": None}
            continue
        hists = {c: np.sum([np.asarray(lg["rpm_hist"]) for lg in v], axis=0) for c, v in sel.items() if v}
        peaks = [np.asarray(lg["rpm_peak"]) for c in SPEED_WEIGHTS for lg in sel[c]]
        sc = C.speed_check([hists["walk_0.25"], hists["stand"]], [SPEED_WEIGHTS["walk_0.25"], SPEED_WEIGHTS["stand"]],
                           peaks, rpm_bin, ones)
        drives = {}
        for i, a in enumerate(acts):
            p99, pk = sc["p99_rpm"][i], sc["peak_rpm"][i]
            lr = min(C.CAP_RPM / p99 if p99 > 0 else math.inf, C.PEAK_FACTOR * C.CAP_RPM / pk if pk > 0 else math.inf)
            drives[a] = {"drive": C.drive_of(a), "p99_rpm": p99, "peak_rpm": pk, "p99_pass": sc["p99_pass"][i],
                         "peak_pass": sc["peak_pass"][i], "largest_r_the_check_allows": None if math.isinf(lr) else lr}
        b = {"read": True, "seeds": seeds, "drives": drives, "pass_every_drive": sc["pass"],
             "worst_p99": max(((d["p99_rpm"], a) for a, d in drives.items())),
             "worst_peak": max(((d["peak_rpm"], a) for a, d in drives.items())),
             "falls_in_these_episodes": falls, "unstable_episodes": []}
        if "walk_0.15" in hists:
            s15 = C.speed_check([hists["walk_0.15"]], [1.0], [np.asarray(lg["rpm_peak"]) for lg in sel["walk_0.15"]],
                                rpm_bin, ones)
            b["walk_0.15_beside"] = {"p99_rpm": dict(zip(acts, s15["p99_rpm"])),
                                     "peak_rpm": dict(zip(acts, s15["peak_rpm"])), "pass_every_drive": s15["pass"]}
        blocks[blk] = b
    return {"rule": "E2(a)'s speed check at today's drives (r = 1.0), on every leg drive: p99 <= 83 rpm and peak <= "
                    "91.3 rpm (1.1 x 83); walking 0.25 m/s and standing weighted 0.75 / 0.25, the block's four "
                    "episodes of each pooled; read on each seed block (E2(a) needs both); a block with an "
                    "\"unstable_simulation\" episode is not read (E2(a) took none)",
            "evidence": EVIDENCE["H2"], "lines": {"p99_rpm": C.CAP_RPM, "peak_rpm": C.PEAK_FACTOR * C.CAP_RPM},
            "rpm_bin": rpm_bin, "blocks": blocks,
            "unstable_episodes": sum(len(b["unstable_episodes"]) for b in blocks.values()),
            "blocks_not_read": [k for k, b in blocks.items() if not b["read"]],
            "pass_every_drive_both_blocks": (None if any(not b["read"] for b in blocks.values()) else
                                             bool(len(blocks) == 2 and all(b["pass_every_drive"]
                                                                           for b in blocks.values()))),
            "x6_note": "the 83 rpm line is applied to the X6-60 fore elbows too, as E2 did (prereg item 6); their own "
                       "allowance, 0.70 x 176 rpm x 42 / 48 = 108 rpm (rl/analysis/gait_pipe1.py RPM_ALLOW), is shown "
                       "beside it there and is not a line here",
            "largest_r_note": "supporting, not an E2(a) figure: per drive the largest reduction at which the check "
                              "would still pass, min(83 / p99, 91.3 / peak); both figures scale exactly with r"}


def _share(v: np.ndarray, below_m: float) -> dict:
    n = int((v < below_m).sum())
    return {"count": n, "share": float(n / len(v)) if len(v) else 0.0}


def _clash_summary(B: dict, LB: dict, mask=None) -> dict:
    out = {}
    for clash in ("9", "10"):
        keys = [k for k, c in C.CLASH_OF.items() if c == clash]
        for tag, kk in (("", keys), ("_soles_aside", [f"{k}_soles_aside" for k in keys])):
            v = np.min(np.vstack([np.asarray(B[k]) if mask is None else np.asarray(B[k])[mask] for k in kk]), axis=0)
            out[f"#{clash}{tag}"] = {"least_mm": 1000.0 * float(v.min()) if len(v) else None,
                                     "at_cap": bool(len(v) and v.min() >= C._cp().CAP_M), "samples": int(len(v)),
                                     "under_0mm": _share(v, 0.0), "under_5mm": _share(v, C.CLEAR_MM / 1000.0)}
        lb = np.min(np.vstack([np.asarray(LB[k]) if mask is None else np.asarray(LB[k])[mask] for k in keys]), axis=0)
        out[f"#{clash}"]["lower_bound_mm"] = 1000.0 * float(lb.min()) if len(lb) else None
    for k in ("9L", "9R"):
        v = np.asarray(B[k]) if mask is None else np.asarray(B[k])[mask]
        lb = np.asarray(LB[k]) if mask is None else np.asarray(LB[k])[mask]
        out[f"#9 side {k}"] = {"least_mm": 1000.0 * float(v.min()) if len(v) else None,
                               "under_0mm": _share(v, 0.0), "under_5mm": _share(v, C.CLEAR_MM / 1000.0),
                               "lower_bound_mm": 1000.0 * float(lb.min()) if len(lb) else None}
    return out


def clash_poses(geom, Q) -> tuple:
    """Per pose (rows of ``Q``, rad): ClashGeometry's clearances (``batch``'s keys, the same calls in the same order)
    and the containing-capsule lower bound per clash key (runners/E1/beyond_cap_e1.py ``bounds_for``), in metres."""
    CP = geom.CP
    Q = np.asarray(Q, dtype=np.float64).reshape(-1, len(C.LOG_JOINTS))
    B = {k: np.zeros(len(Q)) for k in C.CLASH_PAIRS}
    B.update({f"{k}_soles_aside": np.zeros(len(Q)) for k in C.CLASH_PAIRS})
    LB = {k: np.zeros(len(Q)) for k in C.CLASH_PAIRS}
    for n, q in enumerate(Q):
        c = geom.clearance(q)          # poses the model at q
        for k in C.CLASH_PAIRS:
            B[k][n], B[f"{k}_soles_aside"][n] = c[k][0], c[k][1]
        d = geom.d
        X = d.geom_xpos[geom.allg]
        hw = np.einsum("nij,nj->ni", d.geom_xmat[geom.allg].reshape(-1, 3, 3), geom.half)
        p0, p1 = X - hw, X + hw
        for key, (ga, gb, _) in geom.pairs.items():
            LB[key][n] = float((CP.seg_dist(p0[ga], p1[ga], p0[gb], p1[gb]) - geom.rad[ga] - geom.rad[gb]).min())
    return B, LB


def clash_reading(logs: list, geom=None, progress=print) -> dict:
    """H3 on E1-style episode logs: every pose pooled (fallen episodes up to their termination, as E1), the least
    clearance and the shares under 0 and 5 mm per clash, with fallen episodes left out beside; every candidate stop
    and the coupled limits (``evaluate_stop``, ``coupled_limit``); the joints' logged percentiles."""
    geom = geom if geom is not None else C.ClashGeometry()
    Q = np.vstack([np.asarray(lg["q"], dtype=np.float64).reshape(-1, len(C.LOG_JOINTS)) for lg in logs])
    ep_of = np.concatenate([np.full(len(lg["q"]), i) for i, lg in enumerate(logs)])
    fell = np.array([lg["fell"] for lg in logs], dtype=bool)[ep_of]
    t0 = time.time()
    B, LB = clash_poses(geom, Q)
    progress(f"clearance: {len(Q)} poses {time.time() - t0:.0f}s")
    t0 = time.time()
    stops = {}
    for s in C.candidate_stops():
        e = C.evaluate_stop(geom, Q, B, s)
        stops[s["id"]] = {**e, "label": s["label"], "record_least_mm_full_range": s["record_least_mm_full_range"]}
    for clash in ("9", "10"):
        cl = C.coupled_limit(B, clash)
        stops[cl["stop"]] = cl
    progress(f"stops: {len(stops)} {time.time() - t0:.0f}s")
    deg = np.degrees(Q)
    perc = {}
    for j, jn in enumerate(C.LOG_JOINTS):
        p1, p50, p99 = np.percentile(deg[:, j], [1, 50, 99])
        perc[jn] = {"p1_deg": float(p1), "p50_deg": float(p50), "p99_deg": float(p99),
                    "min_deg": float(deg[:, j].min()), "max_deg": float(deg[:, j].max())}
    by_cond = {}
    for cond in dict.fromkeys(lg["condition"] for lg in logs):
        sel = np.isin(ep_of, [i for i, lg in enumerate(logs) if lg["condition"] == cond])
        by_cond[cond] = {"episodes": sum(lg["condition"] == cond for lg in logs),
                         "falls": sum(lg["fell"] for lg in logs if lg["condition"] == cond),
                         "unstable": sum(bool(lg.get("unstable")) for lg in logs if lg["condition"] == cond),
                         "samples": int(sel.sum()), **{k: {kk: v[kk] for kk in ("least_mm", "under_0mm", "under_5mm")}
                                                      for k, v in _clash_summary(B, LB, sel).items()
                                                      if k in ("#9", "#10")}}
    return {"rule": "E1's logging on this one controller: #9 (either side) and #10 clearance at every logged pose, "
                    "capped at 50 mm; a stop is ACCEPTABLE on a controller if the least clearance with it applied is "
                    ">= 5 mm and it clips at most 1 % of the samples (E1 needs it on every controller); a clash is "
                    "REACHED if two of E1's five controllers overlap (< 0 mm), which one policy cannot show alone; "
                    "an \"unstable_simulation\" ending counts as a fall and is flagged, and a pose with a non-finite "
                    "angle is dropped and counted (E1, prereg section 3 item 4)",
            "evidence": EVIDENCE["H3"],
            "lines": {"clear_mm": C.CLEAR_MM, "clip_share": C.CLIP_SHARE, "cap_mm": 1000.0 * C._cp().CAP_M},
            "episodes": len(logs), "falls": int(sum(lg["fell"] for lg in logs)),
            "unstable": int(sum(bool(lg.get("unstable")) for lg in logs)),
            "unstable_episodes": [f"{lg['condition']} {lg['seed']}" for lg in logs if lg.get("unstable")],
            "q_nonfinite_dropped": int(sum(int(lg.get("q_nonfinite_dropped", 0)) for lg in logs)),
            "samples": int(len(Q)),
            "all": _clash_summary(B, LB), "fallen_left_out": _clash_summary(B, LB, ~fell),
            "stops": stops, "joint_percentiles_deg": perc, "by_condition": by_cond,
            "lower_bound_note": "supporting (E1 added it after a result, e1_beyond_cap.json): the least "
                                "containing-capsule bound over every pose and part pair, a true lower bound on the "
                                "clearance beyond the 50 mm cap; no exact distance is taken here"}


# ===================================================================================================== the reference
def fore128_reference(root: Path = CANDIDATES) -> dict | None:
    """The four fore128 policies' stored E1, E2(a) and E3 figures for the same readings, from the committed result
    files (None if they are not there). E2(a) kept the reduced drives only, so the hip rolls' speeds are not in it."""
    try:
        e1 = json.loads((root / "E1" / "e1_summary.json").read_text())
        bc = json.loads((root / "E1" / "e1_beyond_cap.json").read_text())
        e2 = json.loads((root / "E2" / "e2a_summary.json").read_text())
        e3 = json.loads((root / "E3" / "e3_summary.json").read_text())
    except (OSError, ValueError):
        return None
    out = {"source": str(root.relative_to(BUILD)) + " (E1/e1_summary.json, E1/e1_beyond_cap.json, "
                                                    "E2/e2a_summary.json, E3/e3_summary.json)", "policies": {}}
    for p in C.E1_POLICIES:
        h1 = {s0: {k: e3["courses"][f"{p}@{s0}"][k] for k in ("C1_c", "C1_joint", "C2", "C2_joint", "MEETS_on_course")}
              for s0 in ("700000", "710000")}
        h2 = {}
        for r in e2["speed_checks"]:
            if r["policy"] == p and r["r"] == 1.0 and r["placement"] == "both":
                h2[r["block"]] = {"drives": r["drives"], "worst_p99": max(zip(r["p99_rpm"], r["drives"])),
                                  "worst_peak": max(zip(r["peak_rpm"], r["drives"])), "pass": r["pass"]}
        rep = e1["reported"][p]["all"]
        h3 = {f"#{c}": {"least_mm": rep[f"#{c}"]["least"]["least_mm"], "under_0_share": rep[f"#{c}"]["under_0_share"],
                        "under_5mm_share": rep[f"#{c}"]["under_5mm_share"],
                        "lower_bound_mm": min(bc["per_controller"][p][k]["lower_bound_mm"]
                                              for k, cc in C.CLASH_OF.items() if cc == c)} for c in ("9", "10")}
        h3["stops_clipped_share"] = {s: v["clipped_share"] for s, v in e1["per_controller_judged"][p]["stops"].items()}
        h3["samples"] = rep["samples"]
        out["policies"][p] = {"H1": h1, "H1_met": e3["verdict"][p]["MEETS_HEAT_RULES_AT_60CM"], "H2": h2, "H3": h3}
    P = out["policies"]
    out["worst_of_four"] = {
        "H1_C1_c": max((v["H1"][s]["C1_c"], f"{p} {s}") for p, v in P.items() for s in v["H1"]),
        "H1_C2": max((v["H1"][s]["C2"], f"{p} {s}") for p, v in P.items() for s in v["H1"]),
        "H2_p99_rpm": max((v["H2"][b]["worst_p99"][0], f"{p} {b} {v['H2'][b]['worst_p99'][1]}") for p, v in P.items()
                          for b in v["H2"]),
        "H2_peak_rpm": max((v["H2"][b]["worst_peak"][0], f"{p} {b} {v['H2'][b]['worst_peak'][1]}")
                           for p, v in P.items() for b in v["H2"]),
        "H3_least_mm": {c: min((v["H3"][c]["least_mm"], p) for p, v in P.items()) for c in ("#9", "#10")},
        "H3_lower_bound_mm": {c: min((v["H3"][c]["lower_bound_mm"], p) for p, v in P.items()) for c in ("#9", "#10")}}
    return out


# ========================================================================================================== outputs
def git_state() -> dict:
    try:
        st = subprocess.run(["git", "-C", str(BUILD), "status", "--porcelain", "--", "."], capture_output=True,
                            text=True, timeout=20)
        return {"build_tree_clean": st.returncode == 0 and not st.stdout.strip(),
                "changed_paths": st.stdout.splitlines()[:20] if st.returncode == 0 else None}
    except Exception:  # noqa: BLE001 - recorded as unknown, not hidden
        return {"build_tree_clean": None, "changed_paths": None}


def _rel(p: Path) -> str:
    p = Path(p).resolve()
    repo = BUILD.parents[1].resolve()
    return str(p.relative_to(repo)) if p.is_relative_to(repo) else str(p)


def loaded_modules() -> dict:
    """The file each of the build modules the readings use was actually loaded from (a ``TRIKE_ENV_DIR`` export's
    copy, if one was), with its sha256 now."""
    out = {}
    for name in LOADED_MODULES:
        f = getattr(sys.modules.get(name), "__file__", None)
        if f:
            out[name] = {"path": _rel(Path(f)), "sha256": C.sha256_file(Path(f))}
    return out


def run_state(bundle: dict) -> dict:
    """The commit, the build tree's state and the sha256 of this file, the frozen code and the build tools
    (``candidate_checks.provenance``), with the env actually loaded and the torch, stable-baselines3 and gymnasium
    versions that build and run the policy."""
    import gymnasium
    import stable_baselines3
    import torch
    te = sys.modules.get("trike_env")
    prov = C.provenance(runner=HERE, extra={"run_record": bundle["record"]})
    prov.update(torch=torch.__version__, stable_baselines3=stable_baselines3.__version__,
                gymnasium=gymnasium.__version__)
    tf = Path(te.__file__).resolve() if te is not None else None
    prov["environment"] = {"TRIKE_ENV_DIR": os.environ.get("TRIKE_ENV_DIR"),
                           "from_TRIKE_ENV_DIR": bool(os.environ.get("TRIKE_ENV_DIR")),
                           "trike_env_path": _rel(tf) if tf else None,
                           "trike_env_sha256": C.sha256_file(tf) if tf else None,
                           "tree_trike_env_sha256": C.sha256_file(BUILD / "rl" / "trike_env.py")}
    return {"git": git_state(), "provenance": prov}


def state_changes(start: dict, end: dict) -> list:
    """What differs between two ``run_state`` readings: the commit, the tree's changed paths, a file's sha256."""
    out = []
    if start["provenance"]["commit"] != end["provenance"]["commit"]:
        out.append(f"commit {start['provenance']['commit']} -> {end['provenance']['commit']}")
    if start["git"] != end["git"]:
        out.append(f"build tree {start['git']} -> {end['git']}")
    a, b = start["provenance"]["sha256"], end["provenance"]["sha256"]
    out += [f"sha256 of {k} changed" for k in sorted(set(a) | set(b)) if a.get(k) != b.get(k)]
    ea, eb = start["provenance"]["environment"], end["provenance"]["environment"]
    out += [f"environment {k} changed" for k in ea if ea[k] != eb.get(k)]
    return out


def _f(x, nd=2):
    return "-" if x is None else f"{x:.{nd}f}"


def markdown(res: dict) -> str:
    R, pol = res["readings"], res["policy"]
    L = [f"# Hardware readings: {res['label']}", "",
         f"{res['date']}, `rl/analysis/hardware_readings.py` (sha256 `{res['tool_sha256'][:16]}`), commit "
         f"`{(res['provenance']['commit'] or 'unknown')[:8]}`"
         f"{'' if res['git'].get('build_tree_clean') else ' (build tree not clean)'}, read before the run. "
         "**SIMULATION** and **DESK** only; nothing is measured. " + NOT_A_VERDICT, ""]
    env = res["provenance"].get("environment", {})
    L += [f"Env `{env.get('trike_env_path')}` (sha256 `{(env.get('trike_env_sha256') or '')[:16]}`"
          + (f"; TRIKE_ENV_DIR `{env['TRIKE_ENV_DIR']}`" if env.get("TRIKE_ENV_DIR") else "; the tree's") + ")."
          + ("" if res.get("state_at_end", {}).get("same_as_at_start", True) else
             " **The tree or a recorded file changed during the run:** " + "; ".join(res["state_at_end"]["changes"])
             + "."), "",
         f"Policy `{pol['zip']}` (sha256 `{pol['zip_sha256'][:16]}`), VecNormalize `{pol['vecnormalize']}` "
         f"(`{pol['vecnormalize_sha256'][:16]}`), run record `{pol['run_record']}` (`{pol['run_record_sha256'][:16]}`); "
         f"{pol['inputs']} inputs. Model `{res['model']['path']}` (`{res['model']['sha256'][:16]}`).", ""]
    ref = res.get("fore128_reference")
    if "H1" in R:
        h = R["H1"]
        L += ["## H1 Heat at 35 C (E3's rule; DESK on SIMULATED torques)", "",
              f"Loop: {h['loop']['walk_s']:g} s walking at a {h['loop']['walk_command_mps']:g} m/s command and "
              f"{h['loop']['stand_s']:g} s standing, for one pack; method A, 8 min time constant. Lines: C1 <= 90 C, "
              "C2 <= 0.80, on both courses.", "",
              "| Course (seed0) | Walk speed, m/s (SIMULATION) | C1, C (DESK) | C2 (DESK) | Deciding drive | Mirror "
              "| E3 rule on this course |", "|---|---|---|---|---|---|---|"]
        for s0, r in h["courses"].items():
            if not r["measured"]:
                L.append(f"| {s0} | - | - | - | - | - | no ({r['why_not']}) |")
                continue
            dm = r["deciding"]
            L.append(f"| {s0} | {_f(r['segment_speed_mps'][h['loop']['walk_segment']], 4)} | {_f(r['C1_c'])} "
                     f"({r['C1_joint']}) | "
                     f"{_f(r['C2'], 4)} ({r['C2_joint']}) | {dm['joint']} {_f(dm['ratio'], 4)} | {dm['mirror']} "
                     f"{_f(dm['mirror_ratio'], 4)} | {'met' if r['meets_on_course'] else 'not met: ' + r['why_not']} |")
        L += ["", f"Worst of the two: C1 {_f(h['worst_C1_c'])} C, C2 {_f(h['worst_C2'], 4)}. E3's rule on both "
                  f"courses: **{'met' if h['e3_rule_met_on_both_courses'] else 'not met'}**."]
        uns = [f"{s0}: {', '.join(r['unstable_segments'])}" for s0, r in h["courses"].items() if r["unstable_segments"]]
        dl = sorted({x for r in h["courses"].values() for x in (r.get("delay_steps_used") or [])})
        L += ["", f"Delay each segment ran with: {', '.join(f'{x} ms' for x in dl) or 'not recorded'} (1 ms steps). "
                  "Segments ended \"unstable_simulation\" (counted as falls, as E3 counts them): "
                  + ("; ".join(uns) if uns else "none") + "."]
        if ref:
            w = ref["worst_of_four"]
            L += ["", f"Beside it, the four fore128 policies (E3, stored; DESK): worst C1 {w['H1_C1_c'][0]:.2f} C "
                      f"({w['H1_C1_c'][1]}), worst C2 {w['H1_C2'][0]:.4f} ({w['H1_C2'][1]}); per seed (700000 / "
                      "710000): " + "; ".join(
                          f"{p.split('-')[1]} {v['H1']['700000']['C1_c']:.2f} / {v['H1']['710000']['C1_c']:.2f} C, "
                          f"{v['H1']['700000']['C2']:.4f} / {v['H1']['710000']['C2']:.4f}"
                          f" ({'met' if v['H1_met'] else 'not met'})" for p, v in ref["policies"].items()) + "."]
        L.append("")
    if "H2" in R:
        h = R["H2"]
        blks = list(h["blocks"])
        L += ["## H2 Drive speed at today's drives, r = 1.0 (E2(a)'s check; DESK on SIMULATION logs)", "",
              "Lines: p99 <= 83 rpm, peak <= 91.3 rpm, on every leg drive (the X6-60 fore elbows held to 83 rpm too). "
              "Walking 0.25 m/s and standing weighted 0.75 / 0.25.", "",
              "| Drive | " + " | ".join(f"Block {b}: p99 / peak, rpm" for b in blks) + " | Largest r allowed "
              "(supporting) |", "|---|" + "---|" * len(blks) + "---|"]
        for a in C.LEG_ACTUATORS:
            cells, lrs = [], []
            for b in blks:
                if not h["blocks"][b]["read"]:
                    cells.append("not read")
                    continue
                d = h["blocks"][b]["drives"][a]
                flag = "" if d["p99_pass"] and d["peak_pass"] else " **over**"
                cells.append(f"{d['p99_rpm']:.1f} / {d['peak_rpm']:.2f}{flag}")
                lrs.append(d["largest_r_the_check_allows"])
            lr = min((x for x in lrs if x is not None), default=None)
            L.append(f"| {a} ({C.drive_of(a)}) | " + " | ".join(cells) + f" | {_f(lr, 3)} |")
        both = h["pass_every_drive_both_blocks"]
        L += ["", "Every drive under both lines on both blocks: **"
              + ("not read" if both is None else "yes" if both else "no") + "**."]
        for b in blks:
            v = h["blocks"][b]
            L.append(f"Block {b}: falls {', '.join(v['falls_in_these_episodes']) or 'none'}; \"unstable_simulation\" "
                     f"{', '.join(v['unstable_episodes']) or 'none'}"
                     + ("" if v["read"] else f" (**not read**: {v['why_not']})") + ".")
        if ref:
            w = ref["worst_of_four"]
            L += ["", f"Beside it, the four fore128 policies (E2(a), stored, hip pitch and knee drives only; the hip "
                      f"rolls are not in E2(a)'s files): worst p99 {w['H2_p99_rpm'][0]:.1f} rpm ({w['H2_p99_rpm'][1]}), "
                      f"worst peak {w['H2_peak_rpm'][0]:.2f} rpm ({w['H2_peak_rpm'][1]})."]
        L.append("")
    if "H3" in R:
        h = R["H3"]
        L += ["## H3 Clash logging (E1; SIMULATION logs, DESK geometry)", "",
              f"{h['episodes']} episodes ({h['falls']} fell; {h['unstable']} ended \"unstable_simulation\", counted as "
              f"falls as E1 counts them), {h['samples']} poses every 10 ms ({h['q_nonfinite_dropped']} non-finite poses "
              "dropped). Clearances are capped at 50 mm as in E1 (50.00 means 50 mm or more).", "",
              "| Clash | Least, mm | Under 0 mm | Under 5 mm | Lower bound beyond the cap, mm (supporting) |",
              "|---|---|---|---|---|"]
        for c in ("#9", "#10"):
            v = h["all"][c]
            L.append(f"| {c} | {_f(v['least_mm'])} | {v['under_0mm']['share']:.4%} | {v['under_5mm']['share']:.4%} | "
                     f"{_f(v['lower_bound_mm'])} |")
        L += ["", "| Stop | Clipped share | Least after, mm | ACCEPTABLE on this controller |", "|---|---|---|---|"]
        for sid, e in h["stops"].items():
            L.append(f"| {e.get('label', sid)} ({sid.split(':')[0]}) | {e['clipped_share']:.2%} | "
                     f"{_f(e['least_mm_after'])} | {'yes' if e['acceptable'] else 'no'} |")
        if ref:
            w = ref["worst_of_four"]
            L += ["", f"Beside it, the four fore128 policies (E1, stored): least #9 {w['H3_least_mm']['#9'][0]:.2f} mm "
                      f"and #10 {w['H3_least_mm']['#10'][0]:.2f} mm (every pose at the cap), lower bounds "
                      f"{w['H3_lower_bound_mm']['#9'][0]:.2f} mm ({w['H3_lower_bound_mm']['#9'][1]}) and "
                      f"{w['H3_lower_bound_mm']['#10'][0]:.2f} mm ({w['H3_lower_bound_mm']['#10'][1]}); per-stop clip "
                      "shares in the JSON (`fore128_reference`)."]
        L.append("")
    L += ["## What these readings do not cover", "",
          "Straight walking, standing and sideways pushes on a flat floor only (no turns, starts or stops); an ideal "
          "servo; an open-air one-node thermal model with no shell; 20 s episodes; the stops read on this policy's "
          "logged poses, not on a gait trained with them. Full figures and provenance: `hardware_readings.json`.", ""]
    return "\n".join(L)


def readings(bundle: dict, which=READINGS, label=None, out: Path | None = None, save_logs=False,
             progress=print) -> dict:
    """Run what the requested readings need and return the result (written to ``out`` if given)."""
    t_start = time.time()
    code_sha = check_frozen_code()
    te = env_module()               # the sweep's loaders first, so TRIKE_ENV_DIR is honoured on --zip too
    import torch
    torch.set_num_threads(1)
    start = run_state(bundle)       # read before anything runs; read again at the end
    inputs = int(te.TrikeEnv(C.policy_env_config(bundle["env_config"], C.MODEL)).observation_space.shape[0])
    if out is not None:
        out.mkdir(parents=True, exist_ok=True)
    res = {"tool": "rl/analysis/hardware_readings.py", "tool_sha256": C.sha256_file(HERE),
           "date": time.strftime("%Y-%m-%d", time.gmtime()), "label": label or bundle["zip"].name,
           "not_a_verdict": NOT_A_VERDICT,
           "evidence": "SIMULATION (MuJoCo 3.10.0 episodes of the build's env) and DESK (thermal model, geometry, "
                       "arithmetic on the simulated logs); nothing measured",
           "policy": {"zip": bundle["zip"].name, "zip_sha256": bundle["zip_sha256"],
                      "vecnormalize": bundle["pkl"].name, "vecnormalize_sha256": bundle["vecnormalize_sha256"],
                      "run_record": bundle["record"].name, "run_record_sha256": bundle["run_record_sha256"],
                      "steps": bundle["steps"], "run_seed": bundle["run_seed"], "net": bundle["net"],
                      "log_std_init": bundle["log_std_init"], "inputs": inputs},
           "model": {"path": str(C.MODEL.relative_to(BUILD)), "sha256": C.sha256_file(C.MODEL)},
           "candidate_checks_sha256": code_sha,
           "settings": {"physics_dt_s": 0.001, "delay_ms": C.DELAY_MS, "episode_s": 20.0, "flat_floor": True,
                        "domain_randomization": False, "observation_noise": "as the run record (E1, H2, H3); on (H1)"},
           "seeds": {"episode_blocks": C.E1_BLOCKS, "conditions": C.POLICY_CONDITIONS,
                     "demo_course_seed0": list(HEAT_SEEDS),
                     "demo_segments": "seed0, seed0 + 1, seed0 + 2: walk 0.25, walk 0.15, stand"},
           "readings": {}, "episodes": []}
    which = tuple(which)
    if "H2" in which or "H3" in which:
        conds = tuple(C.POLICY_CONDITIONS) if "H3" in which else SPEED_CONDITIONS
        logs = run_episodes(bundle, conds, log_dir=(out / "logs") if (save_logs and out) else None,
                            progress=progress)
        res["episodes"] = [{k: v for k, v in lg.items() if k not in ("q", "t", "rpm_hist", "rpm_peak", "actuators")}
                           for lg in logs]
        if "H2" in which:
            res["readings"]["H2"] = speed_reading(logs)
        if "H3" in which:
            res["readings"]["H3"] = clash_reading(logs, progress=progress)
    if "H1" in which:
        courses = run_courses(bundle, progress=progress)
        res["readings"]["H1"] = heat_reading(courses)
        check_measuring_code("after the demo courses ran and H1 was read")      # before the courses are written
        if out is not None:
            for s0, d in courses.items():
                (out / f"demo_course_seed{s0}.json").write_text(json.dumps(d, indent=1, default=float) + "\n")
    res["fore128_reference"] = fore128_reference()
    res["git"], res["provenance"] = start["git"], start["provenance"]
    end = run_state(bundle)
    changes = state_changes(start, end)
    res["state_at_end"] = {"same_as_at_start": not changes, "changes": changes,
                           **({"git": end["git"], "commit": end["provenance"]["commit"]} if changes else {})}
    check_measuring_code("after the run")                    # before the outputs are written
    res["modules_loaded"] = loaded_modules()
    res["measuring_code_check"] = {
        "rule": "every module of LOADED_MODULES other than the env (trike_env, environments.shared.*) loaded from this "
                "build tree, and no module but trike_env from the TRIKE_ENV_DIR folder; checked before the episodes "
                "and the courses ran, after H1 was read and at the end, else refused with no readings written",
        "not_from_tree": modules_not_from_tree()}
    res["wall_s"] = round(time.time() - t_start, 1)
    if out is not None:
        (out / "hardware_readings.json").write_text(jdump(res))
        (out / "hardware_readings.md").write_text(markdown(res))
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--zip", help="the policy's checkpoint zip (trike60_<steps>_steps.zip)")
    src.add_argument("--ckpt-dir", help="a folder holding the pair; the newest pair is read")
    ap.add_argument("--vecnormalize", help="its VecNormalize pickle (with --zip)")
    ap.add_argument("--run-record", default=None, help="the run's run_record.json (default: beside the zip or one up)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--label", default=None, help="a name for the policy in the outputs (default: the zip's name)")
    ap.add_argument("--readings", default="H1,H2,H3", help="which readings, e.g. H1,H3 (default all three)")
    ap.add_argument("--save-logs", action="store_true", help="also keep each episode's log (npz) under OUT/logs")
    a = ap.parse_args(argv)
    which = tuple(x.strip().upper() for x in a.readings.split(",") if x.strip())
    try:
        bad = [x for x in which if x not in READINGS]
        if bad or not which:
            raise Refusal(f"--readings takes H1, H2 and H3, got {a.readings!r}")
        if a.zip:
            if not a.vecnormalize:
                raise Refusal("--zip needs --vecnormalize")
            zp, pk = Path(a.zip), Path(a.vecnormalize)
        else:
            try:
                zp, pk = C._sweep().find_checkpoint(Path(a.ckpt_dir))
            except FileNotFoundError as exc:
                raise Refusal(str(exc)) from exc
        bundle = load_bundle(zp, pk, a.run_record)
        out = Path(a.out)
        out.mkdir(parents=True, exist_ok=True)
        res = readings(bundle, which, a.label, out, a.save_logs)
    except Refusal as exc:
        print(f"REFUSED: {exc}. No readings were written.", file=sys.stderr)
        return 2
    R = res["readings"]
    if "H1" in R:
        h = R["H1"]
        print(f"H1 heat at 35 C (DESK): worst C1 {_f(h['worst_C1_c'])} C, worst C2 {_f(h['worst_C2'], 4)}; E3's rule "
              f"on both courses: {'met' if h['e3_rule_met_on_both_courses'] else 'not met'}")
    if "H2" in R:
        h = R["H2"]
        for b, v in h["blocks"].items():
            if not v["read"]:
                print(f"H2 speed, block {b}: not read ({v['why_not']}: {', '.join(v['unstable_episodes'])})")
                continue
            print(f"H2 speed, block {b} (DESK on SIMULATION logs): worst p99 {v['worst_p99'][0]:.1f} rpm "
                  f"({v['worst_p99'][1]}), worst peak {v['worst_peak'][0]:.2f} rpm ({v['worst_peak'][1]}); every "
                  f"drive under 83 / 91.3: {'yes' if v['pass_every_drive'] else 'no'}")
    if "H3" in R:
        h = R["H3"]
        print(f"H3 clash (SIMULATION logs, DESK geometry): {h['samples']} poses; least #9 {_f(h['all']['#9']['least_mm'])}"
              f" mm, #10 {_f(h['all']['#10']['least_mm'])} mm (capped at 50); under 5 mm "
              f"{h['all']['#9']['under_5mm']['share']:.4%} / {h['all']['#10']['under_5mm']['share']:.4%}")
    if not res["state_at_end"]["same_as_at_start"]:
        print("WARNING: the tree or a recorded file changed during the run: " + "; ".join(res["state_at_end"]["changes"]))
    print(f"wrote {Path(a.out) / 'hardware_readings.json'} and hardware_readings.md ({res['wall_s']:.0f} s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
