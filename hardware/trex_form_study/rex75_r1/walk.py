"""Replay original and revised 75 cm candidate. See WALK.md. This is a simulation diagnostic."""

# The archived study path and MuJoCo/BLAS environment must be set before scientific imports.
# ruff: noqa: E402

import argparse
import csv
import itertools
import json
import multiprocessing as mp
import os
import sys
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
if "STUDY" not in os.environ:
    raise SystemExit("Set STUDY to the archived hardware/trex_form_study directory. See WALK.md.")
STUDY = Path(os.environ["STUDY"]).expanduser().resolve()
if not (STUDY / "designlab/stage1/plant.py").is_file():
    raise SystemExit(f"Missing archived designlab sources at {STUDY}. See WALK.md.")
MAIN = Path(os.environ.get("MAIN", HERE.parents[2])).expanduser().resolve()
REGEN = Path(os.environ.get("REGEN", str(HERE / "input"))).resolve()
BODY = "75-M-H-10"
ARCHIVE = HERE / "input/archived.xml"
LEDGER = HERE / "input/archived.json"
OLD = STUDY / "stage1/runs/2026-11-08" / BODY
ORIGINAL_SHA = "0517e4d3c00899bc49a044b0d89902c2b78b63dcf206e9ded8e0b9396e881c7c"
sys.path[:0] = [str(STUDY), str(MAIN), str(HERE)]
os.environ["MUJOCO_GL"] = "disable"
for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[k] = "1"

import mujoco
import numpy as np
from designlab.stage1 import panels, plant, speedfit, tune
from designlab.stage2 import bar, servo
from walk_capture import Capture, audit, sample_step


def require(ok, message):
    if not ok:
        raise ValueError(message)


def get_docs():
    return {k: json.loads((OLD / k).read_text()) for k in ("refs.json", "transitions.json")}


def verify_inputs(xml):
    original = ARCHIVE
    source = plant.verify(BODY, original)
    require(source["file_sha256"] == ORIGINAL_SHA, "Unexpected archive version")
    hashes = {
        "original": ORIGINAL_SHA,
        "tune.json": plant.sha256(OLD / "tune.json"),
        "archived.json": plant.sha256(LEDGER),
    }
    require(
        hashes["tune.json"] == "d451e7c580396a2644f4270f148b7120892e60f93e034c9245a286218702ba62",
        "Wrong control gains file",
    )
    require(
        hashes["archived.json"] == "2bc06ad1dd9b67985678fbd363c1b6cf0c7dc2964a4ce6fb9e9c7407b81982b7",
        "Wrong IMU ledger",
    )
    for group, doc, keys in (
        ("references", "refs.json", ["nominal", "brisk"]),
        ("transitions", "transitions.json", ["start", "stop", "nominal_to_brisk"]),
    ):
        for key in keys:
            info = get_docs()[doc][group][key]
            require((REGEN / BODY / info["file"]).is_file(), "Missing reference data. Run python references.py first.")
            hashes[info["file"]] = plant.sha256(REGEN / BODY / info["file"])
            require(hashes[info["file"]] == info["sha256"], f"Mismatched {key} data")
    if xml:
        hashes["refined"] = plant.sha256(xml)
        # Check the interface of the raw models, prior to the study's tendon conversion.
        a, b = [mujoco.MjModel.from_xml_path(str(f)) for f in (original, xml)]
        for kind, count in (("joint", "njnt"), ("actuator", "nu"), ("body", "nbody")):

            def names(model):
                return [getattr(model, kind)(i).name for i in range(getattr(model, count))]

            require(names(a) == names(b), "Mismatch in " + kind + " names/order")
        for attr in (
            "jnt_type",
            "jnt_qposadr",
            "jnt_dofadr",
            "jnt_axis",
            "key_qpos",
            "actuator_trnid",
            "actuator_trntype",
        ):
            require(np.array_equal(getattr(a, attr), getattr(b, attr)), "Mismatch in " + attr)
    return hashes


def build(model, xml, digest):
    if model == "original":
        with patch.object(plant, "model_files", return_value=(ARCHIVE, LEDGER)):
            return plant.build(BODY, bus=24)
    # Keep the exact archived build path, but use the exploratory XML and its own
    # identity. The original ledger supplies only the IMU site. No files edited.
    original, ledger = ARCHIVE, LEDGER
    source = plant.verify(BODY, original)

    def check_candidate(body, path):
        require(body == BODY and path == xml and plant.sha256(path) == digest, "Refined model changed during batch")
        return dict(
            source,
            file=path.name,
            file_sha256=digest,
            matches_record=digest == ORIGINAL_SHA,
            matches_plan=digest == ORIGINAL_SHA,
            variant="local design experiment",
        )

    with patch.object(plant, "model_files", return_value=(xml, ledger)), patch.object(plant, "verify", check_candidate):
        return plant.build(BODY, bus=24)


def execute(job):
    os.chdir(STUDY)
    model, xml, digest, poses, gait, setting, delay, fit, seed, lift, tail_scale = job
    ctx = panels.Context(BODY, REGEN / BODY, get_docs())
    cond = next(c for c in panels.conditions() if c.name == gait)
    p = build(model, xml, digest)
    require(p.settled, "Could not settle at home")
    ctx._plants["hard", None] = p
    b = ctx.built(cond)
    require(b.p is p, "Incorrect model used in episode")
    if lift:
        from swing import trim

        trim(b, REGEN / BODY, lift)
    if tail_scale != 1:
        i = list(p.joints).index("tail_yaw")
        for seg in b.track.segments:
            # S contains q, qdot, torque and qddot in joint order, centered at tail home = 0.
            assert seg.S.shape[1] == 4 * len(p.joints)
            seg.S[:, i :: len(p.joints)] *= tail_scale
    key = f"R2/{fit}"
    controller = panels.tracker_rows(BODY, OLD, [key])[key]
    if setting in ("X4high", "X4mid"):
        a = servo.nominal()
        inertia = 0.106 if setting == "X4high" else 0.039
        params = replace(a, name=setting, armature=(inertia, *a.armature[1:]))
        controller = servo.Served(controller, params, name=f"SV2/{fit}/{setting}")
    elif setting != "base":
        controller = servo.Served(controller, setting)
    with (
        patch.object(mujoco, "mj_step", sample_step),
        patch.object(panels.Built, "recorder", lambda _: Capture()),
        speedfit.servo_delay(p, delay // 2),
    ):
        b, out, rec = controller.episode(ctx, cond, seed)
    require(not out.get("mujoco_warnings"), "MuJoCo simulation warnings")
    results = panels.judge(b, out, rec, seed)
    w = results["measures"]["window"]
    if poses:
        suffix = f"_lift{lift:g}" if lift else ""
        if tail_scale != 1:
            suffix += f"_tail{tail_scale:g}"
        path = poses / f"{model}_{gait}_{setting}_{delay}_{fit}_{seed}{suffix}.npz"
        np.savez_compressed(
            path,
            qpos=rec.full_qpos[: rec.used + 1],
            dt=rec.dt,
            xml_sha256=digest,
            torque_nm=rec.F[: rec.used],
            speed_rad_s=rec.V[: rec.used],
            actuator=np.array([dr.actuator for dr in p.drives]),
        )
    strict = {}
    if w.get("complete"):
        gap = bar.readings.air_gap_max(bar.setio.min_planned_swing_s(b.track), bar.RATE)
        strict, _ = bar._toe(b, rec, w["t_start_s"], w["t_end_s"], gap)

    def mm(x):
        return 1000 * x if x is not None else None

    common = dict(
        model=model,
        gait=gait,
        lift_mm=lift,
        scenario=setting,
        delay_ms=delay,
        fit=fit,
        seed=seed,
        xml_sha256=digest,
        mass_kg=p.m.body_subtreemass[p.trunk],
        fell=int(out["fell"]),
        mean_forward_m_s=out["mean_forward_speed_m_s"],
        lateral_drift_m=out["lateral_drift_m"],
        reason=out["fall_cause"],
        tilt_deg=out["tilt_from_home_max_deg"],
        bus_v_min=24 if setting == "base" else controller.readings["bus_v_min"],
        below20_steps=0 if setting == "base" else controller.readings["steps_below_supply_floor"],
    )
    if tail_scale != 1:
        common["tail_scale"] = tail_scale
    loads = list(audit(b, rec, out, common))
    motors = [r for r in loads if r["kind"] == "drive"]
    joints = [r for r in loads if r["kind"] == "joint"]
    legs = [r for r in motors if "tail" not in r["name"] and "neck" not in r["name"]]
    knees = [r for r in legs if "knee" in r["name"]]
    tail = next(r for r in motors if r["name"] == "tail_yaw_servo")
    toe = w.get("toe_clearance_m")
    summary = dict(
        **common,
        duration_s=rec.dt * rec.used,
        speed_target_m_s=b.spec.speed_target,
        walk_speed_m_s=w.get("speed_m_s"),
        walk_drift_m=w.get("lateral_m"),
        duty_l=w["duty"][0] if w.get("duty") else None,
        duty_r=w["duty"][1] if w.get("duty") else None,
        grf_peak_bw=w.get("grf_peak_bw"),
        slip_worst_mm=mm(w.get("slip_worst_m")),
        toe_clearance_mm=mm(toe),
        toe_own_swing_mm=mm(strict.get("toe_clearance_own_swing_m")),
        toe_own_swing_ok=strict.get("ok"),
        toe_threshold_mm=1000 * tune.TOE_H * b.H,
        stage1_failed_terms=" ".join(results["failed_terms"]),
        knee_peak_nm=max(r["peak_nm"] for r in knees),
        knee_demand_peak_nm=max(r["peak_requested_nm"] for r in knees),
        knee_clip_ms=max(r["clipped_ms"] for r in knees),
        tail_clip_ms=tail["clipped_ms"],
        tail_clip_after1s_ms=tail["clipped_after_1s_ms"],
        tail_5s_nm=tail["rolling_5s_rms_nm"],
        strikes=sum(r["stop_strikes"] for r in joints),
        peak_stop_nm=max(r["peak_stop_nm"] for r in joints),
        min_travel_deg=min(r["travel_left_deg"] for r in joints),
        bend_Nm=max(r["bending_peak_nm"] for r in joints),
        radial_N=max(r["radial_peak_N"] for r in joints),
    )
    for label, group in [("knee", knees), ("leg", legs), ("all", motors)]:
        for field, col in (
            ("1s", "rolling_1s_rms_nm"),
            ("5s", "rolling_5s_rms_nm"),
            ("full", "rms_nm"),
            ("speed", "peak_speed_rad_s"),
        ):
            high = max(
                [
                    (r[col] / r["rated_rad_s" if field == "speed" else "plan_nm"], r["name"])
                    for r in group
                    if r[col] is not None
                ],
                default=(None, None),
            )
            summary[label + "_" + field], summary[label + "_" + field + "_motor"] = high
    summary["knee_5s_nm"] = max(
        (r["rolling_5s_rms_nm"] for r in knees if r["rolling_5s_rms_nm"] is not None), default=None
    )
    print(
        model,
        gait,
        setting,
        delay,
        fit,
        seed,
        lift,
        summary["toe_clearance_mm"],
        summary["toe_own_swing_mm"],
        summary["duty_l"],
        summary["duty_r"],
        "fell",
        summary["fell"],
        "knee 5 s",
        summary["knee_5s"],
        "failed",
        summary["stage1_failed_terms"],
        flush=True,
    )
    return summary, loads


def save(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, lineterminator="\n", fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--xml", type=Path, default=HERE / "rex75.xml")
    cli.add_argument("--out", type=Path, default=HERE / "walk.csv")
    cli.add_argument("--lift-mm", nargs="+", type=float, default=[0.0], help="Extra commanded swing lift")
    cli.add_argument(
        "--tail-scale", type=float, nargs="+", default=[1.0], help="Scale yaw reference and torque about zero"
    )
    cli.add_argument("--poses", type=Path, help="Optional directory for 500 Hz qpos trace archives")
    cli.add_argument("--models", nargs="+", choices=("original", "refined"), default=["original", "refined"])
    cli.add_argument("--settings", nargs="+", default=["N", "X4high"])
    cli.add_argument("--gaits", nargs="+", choices=("nominal", "brisk"), default=["nominal", "brisk"])
    cli.add_argument("--delays", nargs="+", type=int, default=[4])
    cli.add_argument("--fits", nargs="+", type=int, choices=(42, 43), default=[42, 43])
    cli.add_argument("--seeds", nargs="+", type=int, default=[3042])
    cli.add_argument("--jobs", type=int, choices=(1, 2), default=2)
    a = cli.parse_args()
    require(all(0 <= s <= 1 for s in a.tail_scale), "Tail scale must be in [0,1]")
    require(__debug__, "Do not disable Python assertions")
    require(all(d >= 0 and d % 2 == 0 for d in a.delays), "Delays must be nonnegative multiples of 2 ms")
    dest, xml = a.out.resolve(), a.xml.resolve()
    dest.parent.mkdir(parents=True, exist_ok=True)
    poses = a.poses.resolve() if a.poses else None
    if poses:
        poses.mkdir(parents=True, exist_ok=True)
    os.chdir(STUDY)
    hashes = verify_inputs(xml if "refined" in a.models else None)
    print(json.dumps(hashes, indent=2), flush=True)
    jobs = [
        (m, xml, hashes[m], poses, *params)
        for m in a.models
        for params in itertools.product(a.gaits, a.settings, a.delays, a.fits, a.seeds, a.lift_mm, a.tail_scale)
    ]
    with mp.Pool(a.jobs) as pool:
        rows = pool.map(execute, jobs, chunksize=1)
    save(dest, [s for s, _ in rows])
    save(dest.with_name(dest.stem + "_loads.csv"), [r for _, rs in rows for r in rs])
    dest.with_name(dest.stem + "_inputs.json").write_text(json.dumps(hashes, indent=2) + "\n")


if __name__ == "__main__":
    main()
