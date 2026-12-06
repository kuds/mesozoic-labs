"""Test fin propulsion and turning from rest; optionally record poses for playback."""

import argparse
import hashlib
import json
import xml.etree.ElementTree as ET
from functools import partial
from pathlib import Path

import mujoco
import numpy as np

from examples.shared.open_water import sample_swimmer

from .strokes import STROKE_PERIOD, set_fin_controls

MODEL_PATH = Path(__file__).with_name("model.xml")
MEDIUM_PATH = MODEL_PATH.parents[1] / "shared" / "still_seawater.xml"
MODES = ("locked", "straight", "left", "right")
CYCLES = 6


def run_validation(trajectory: Path | None = None, *, timestep_factor: float = 1.0) -> dict:
    model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
    if not np.isfinite(timestep_factor) or timestep_factor <= 0:
        raise ValueError("Timestep factor must be positive and finite")
    model.opt.timestep *= timestep_factor
    initial = mujoco.MjData(model)
    mujoco.mj_forward(model, initial)
    tip_ids = [i for i in range(model.nsite) if model.site(i).name.startswith("arm_tip_")]
    span = initial.site("mantle_tip").xpos[0] - initial.site_xpos[tip_ids, 0].min()
    duration = CYCLES * STROKE_PERIOD
    medium = {"density_kg_m3": float(model.opt.density), "viscosity_pa_s": float(model.opt.viscosity)}
    metrics = {}
    poses = {}
    for mode in MODES:
        trace = sample_swimmer(model, "mantle", partial(set_fin_controls, mode=mode), duration)
        metrics[mode] = trace.metrics()
        if trajectory is not None:
            poses[mode] = trace.qpos
    if trajectory is not None:
        np.savez_compressed(
            trajectory,
            time=trace.time,
            locked=poses["locked"],
            straight=poses["straight"],
            left=poses["left"],
            right=poses["right"],
        )

    # With no fluid, the identical internal actuator program cannot translate the system COM.
    # Keep the same gravity compensation, mass, controller, timestep and trial duration.
    model.opt.density = model.opt.viscosity = 0
    trace = sample_swimmer(model, "mantle", partial(set_fin_controls, mode="straight"), duration)
    metrics["fluid_off"] = trace.metrics()
    straight = metrics["straight"]
    checks = {
        "no_contacts": all(row["max_contacts"] == 0 for row in metrics.values()),
        "locked_fins_stay_at_rest": metrics["locked"]["max_com_displacement_m"] < 0.001,
        "no_fluid_no_propulsion": metrics["fluid_off"]["max_com_displacement_m"] < 0.001,
        "straight_progress": straight["forward_m"] > 0.8 and straight["second_half_forward_m"] > 0,
        "straight_course": (
            straight["max_cross_track_m"] < 0.4
            and straight["max_vertical_excursion_m"] < 0.4
            and straight["max_abs_yaw_deg"] < 10
        ),
    }
    for mode, sign in (("left", 1), ("right", -1)):
        row = metrics[mode]
        checks[f"{mode}_turn"] = (
            sign * row["yaw_deg"] > 15
            and sign * row["second_half_yaw_deg"] > 0
            and sign * row["lateral_m"] > 0.16
            and row["forward_m"] > 0.8
        )
    visual_manifest = MODEL_PATH.with_name("surfaces.xml")
    visual_files = [
        visual_manifest,
        *(MODEL_PATH.parent / node.attrib["file"] for node in ET.parse(visual_manifest).iterfind(".//*[@file]")),
    ]
    return {
        "mujoco_version": mujoco.__version__,
        "model_sha256": hashlib.sha256(MODEL_PATH.read_bytes()).hexdigest(),
        "visual_sha256": {
            path.relative_to(MODEL_PATH.parent).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(visual_files)
        },
        "medium_sha256": hashlib.sha256(MEDIUM_PATH.read_bytes()).hexdigest(),
        "stroke_program_sha256": hashlib.sha256(MODEL_PATH.with_name("strokes.py").read_bytes()).hexdigest(),
        "medium": medium,
        "neutral_axial_span_m": float(span),
        "model_mass_kg": float(mujoco.mj_getTotalmass(model)),
        "cycle_count": CYCLES,
        "stroke_period_s": STROKE_PERIOD,
        "duration_s": duration,
        "timestep_s": float(model.opt.timestep),
        "metrics": metrics,
        "checks": checks,
        "passed": all(checks.values()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Write the measured JSON report to this path.")
    parser.add_argument("--trajectory", type=Path, help="Save the four in-water pose traces as an .npz file.")
    parser.add_argument("--timestep-factor", type=float, default=1, help="Use 0.5 for a timestep sensitivity check.")
    args = parser.parse_args()
    result = run_validation(args.trajectory, timestep_factor=args.timestep_factor)
    report = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.write_text(report, encoding="utf-8")
    print(report, end="")
    raise SystemExit(0 if result["passed"] else 1)


if __name__ == "__main__":
    main()
