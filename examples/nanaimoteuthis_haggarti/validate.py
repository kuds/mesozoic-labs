"""Test fin propulsion and turning from rest; optionally record poses for playback or check the record."""

import argparse
import hashlib
import json
import xml.etree.ElementTree as ET
from collections.abc import Sequence
from functools import partial
from pathlib import Path

import mujoco
import numpy as np

from examples.shared.hydrodynamics import AddedMass
from examples.shared.open_water import sample_swimmer

from .physics import MODEL_PATH, NET_WEIGHT_FRACTION, load_swimmer
from .strokes import STROKE_PERIOD, set_fin_controls

MEDIUM_PATH = MODEL_PATH.parents[1] / "shared" / "still_seawater.xml"
RECORD_PATH = MODEL_PATH.with_name("validation.json")
MODES = ("locked", "straight", "left", "right")
CYCLES = 6
# Several symmetric metrics are roundoff of about 1e-16, which a relative tolerance
# alone would hold to about 1e-25, so floats also get an absolute tolerance.
RECORD_RTOL = 1e-9
RECORD_ATOL = 1e-9


def run_validation(trajectory: Path | None = None, *, timestep_factor: float = 1.0) -> dict:
    model = load_swimmer()
    if not np.isfinite(timestep_factor) or timestep_factor <= 0:
        raise ValueError("Timestep factor must be positive and finite")
    model.opt.timestep *= timestep_factor
    duration = CYCLES * STROKE_PERIOD
    solver = AddedMass(model)

    def trial(mode: str):
        return sample_swimmer(model, "mantle", partial(set_fin_controls, mode=mode), duration, step=solver.step)

    initial = mujoco.MjData(model)
    mujoco.mj_forward(model, initial)
    tip_ids = [i for i in range(model.nsite) if model.site(i).name.startswith("arm_tip_")]
    span = initial.site("mantle_tip").xpos[0] - initial.site_xpos[tip_ids, 0].min()
    medium = {"density_kg_m3": float(model.opt.density), "viscosity_pa_s": float(model.opt.viscosity)}
    metrics = {}
    poses = {}
    for mode in MODES:
        trace = trial(mode)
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

    # Cancel weight for both controls to isolate any spurious translation
    # caused by the internal actuators or integration drift.
    model.body_gravcomp[1:] = 1
    metrics["neutral_locked"] = trial("locked").metrics()
    model.opt.density = model.opt.viscosity = 0
    metrics["fluid_off"] = trial("straight").metrics()
    straight = metrics["straight"]
    checks = {
        "no_contacts": all(row["max_contacts"] == 0 for row in metrics.values()),
        "neutral_locked_stays_at_rest": metrics["neutral_locked"]["max_com_displacement_m"] < 0.001,
        "locked_fins_sink": -0.20 < metrics["locked"]["vertical_m"] < -0.13,
        "no_fluid_no_propulsion": metrics["fluid_off"]["max_com_displacement_m"] < 0.001,
        "straight_progress": 2.28 < straight["forward_m"] < 2.76 and straight["second_half_forward_m"] > 0,
        "straight_course": (
            straight["max_cross_track_m"] < 0.4
            and straight["max_vertical_excursion_m"] < 0.4
            and straight["max_abs_yaw_deg"] < 10
        ),
    }
    for mode, sign in (("left", 1), ("right", -1)):
        row = metrics[mode]
        checks[f"{mode}_turn"] = (
            8.9 < sign * row["yaw_deg"] < 13.4
            and sign * row["second_half_yaw_deg"] > 0
            and sign * row["lateral_m"] > 0.31
            and row["forward_m"] > 1.8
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
        "hydrodynamics_sha256": hashlib.sha256(MEDIUM_PATH.with_name("hydrodynamics.py").read_bytes()).hexdigest(),
        "physics_sha256": hashlib.sha256(MODEL_PATH.with_name("physics.py").read_bytes()).hexdigest(),
        "net_weight_fraction": NET_WEIGHT_FRACTION,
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


def record_differences(result: dict, record: dict) -> list[str]:
    """Name every field where a fresh *result* departs from a committed *record*.

    Hashes, versions, flags, counts and keys must be equal. Floats must agree within
    RECORD_RTOL of the recorded value plus RECORD_ATOL.
    """
    # Compare what the report would write, not the Python types that produced it.
    return _differences(json.loads(json.dumps(result, allow_nan=False)), record, "")


def _differences(computed, recorded, name: str) -> list[str]:
    if isinstance(computed, dict) and isinstance(recorded, dict):
        differences = []
        for key in sorted(computed.keys() | recorded.keys()):
            field = f"{name}.{key}" if name else key
            if key not in computed:
                differences.append(f"{field}: recorded {recorded[key]!r}, not computed")
            elif key not in recorded:
                differences.append(f"{field}: computed {computed[key]!r}, not recorded")
            else:
                differences.extend(_differences(computed[key], recorded[key], field))
        return differences
    if type(computed) is float and type(recorded) is float:
        if abs(computed - recorded) <= RECORD_ATOL + RECORD_RTOL * abs(recorded):
            return []
        return [f"{name}: recorded {recorded!r}, computed {computed!r} (difference {computed - recorded:.3g})"]
    if type(computed) is type(recorded) and computed == recorded:
        return []
    return [f"{name}: recorded {recorded!r}, computed {computed!r}"]


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Write the measured JSON report to this path.")
    parser.add_argument("--trajectory", type=Path, help="Save the four in-water pose traces as an .npz file.")
    parser.add_argument("--timestep-factor", type=float, default=1, help="Use 0.25 to repeat at 1 ms.")
    parser.add_argument(
        "--check",
        action="store_true",
        help=f"Compare a fresh 4 ms run with the committed {RECORD_PATH.name} instead of printing the report.",
    )
    args = parser.parse_args(argv)
    if args.check and args.timestep_factor != 1:
        parser.error(f"--check compares with {RECORD_PATH.name}, which is recorded at 4 ms")
    # Read the record first, since --output may name it.
    record = json.loads(RECORD_PATH.read_text(encoding="utf-8")) if args.check else None
    result = run_validation(args.trajectory, timestep_factor=args.timestep_factor)
    report = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.write_text(report, encoding="utf-8")
    if record is None:
        print(report, end="")
        return 0 if result["passed"] else 1
    differences = record_differences(result, record)
    if not differences:
        tolerance = f"rtol {RECORD_RTOL:g} plus atol {RECORD_ATOL:g}"
        print(f"{RECORD_PATH.name} matches this checkout: hashes and flags equal, floats within {tolerance}")
        return 0
    print(f"{RECORD_PATH.name} differs from this checkout in {len(differences)} field(s):")
    for difference in differences:
        print(f"  {difference}")
    path = RECORD_PATH.relative_to(MODEL_PATH.parents[2]).as_posix()
    print(f"If the change is intended, regenerate it from the repository root with --output {path}")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
