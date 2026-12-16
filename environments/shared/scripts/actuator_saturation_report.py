"""Report per-actuator force saturation for any model's plant.

Measures what fraction of simulation steps each actuator spends at its cap,
under (a) settling with the XML home-keyframe controls and (b) scripted gait
excitation about the home-keyframe controls (alternating legs for bipeds,
diagonal-pair trot for the quadrupeds: the brachiosaurus, the dibothrosuchus
and both Triceratops; a swing past a ctrlrange end is held there), and
how much the bounded plant diverges from an unbounded copy under identical
commands. The legs, their sides and fore/hind are read off each model's
:class:`~environments.shared.gait.morphology.Morphology`, not its actuator
names. Written for the stage-2 locomotion investigation
(docs/investigations/STAGE2_RECOMMENDATIONS.md): spike-cap ``forcerange``
sizing validated only against home-control settling clipped a large fraction
of gait torque on every species. Re-run this after any actuator re-sizing,
before spending GPU hours.

A position servo is at its cap when ``|actuator_force| >= 0.999 *
forcerange``. A torque motor (the Triceratops anatomical plant) has no force
limit, so its cap is its command: ``|ctrl| >= 0.999`` of the ctrlrange
half-span (normalized torque), which the open-loop excitation reaches only at
an amplitude of 1. A body that falls during the excitation mixes standing and
fallen steps, so the gait column is also reported over the standing phase
alone, with the fall time.

Usage (``--model-id`` repeats; with none, every model in the species
manifest; ``--hz`` and ``--seconds`` apply to every listed model)::

    python environments/shared/scripts/actuator_saturation_report.py [--model-id SPECIES EMBODIMENT ...] [--hz F]

    # e.g. the brachiosaurus at a 1.5 Hz cadence:
    python environments/shared/scripts/actuator_saturation_report.py \\
        --model-id brachiosaurus_altithorax anatomical --hz 1.5
"""

import argparse
import sys
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

# Add repo root to path
if (_repo_root := str(Path(__file__).resolve().parents[3])) not in sys.path:
    sys.path.insert(0, _repo_root)

# The scripted excitation and the cap predicate are shared with the per-species
# plant tests so the report and the CI pins always measure the same thing.
from environments.shared.actuator_bounds import (
    CLIP_EPS,
    GAIT_AMPLITUDE,
    GAIT_HZ,
    env_leg_phases,
    excite,
    position_actuator_ids,
)
from environments.shared.model_id import ModelId
from environments.shared.paths import ENVIRONMENTS_ROOT, REPOSITORY_ROOT
from environments.shared.species_names import add_model_id_argument, model_ids, parsed_model_ids
from environments.shared.species_registry import env_class

#: The models measured when no ``--model-id`` is given: every model in the species manifest.
DEFAULT_MODEL_IDS = model_ids()
#: The excitation's length, in simulated seconds (2500 steps at the 2 ms timestep most models use).
DEFAULT_SECONDS = 5.0
#: The body has fallen once its root is below this fraction of its home height ...
FALL_HEIGHT_FRACTION = 0.7
#: ... or once its root has tilted more than this far from its home orientation (cosine of 60 degrees).
FALL_TILT_COS = 0.5
#: The stage-config keys of per-episode actuator randomization, reported because they move the plant's headroom.
RANDOMIZATION_KEYS = ("randomize_actuator_kp_scale", "randomize_actuator_force_limit_scale")


@dataclass(frozen=True)
class PlantSaturation:
    """One model's measurement: per actuator, the fraction of steps at the cap, and the root heights."""

    model: Any
    names: tuple[str, ...]
    steps: int
    home: np.ndarray
    gait: np.ndarray
    standing: np.ndarray
    fall_step: int | None
    z_bounded: np.ndarray
    z_unbounded: np.ndarray


def _rotation(quat: np.ndarray) -> np.ndarray:
    matrix = np.zeros(9)
    mujoco.mju_quat2Mat(matrix, np.asarray(quat, dtype=np.float64))
    return matrix.reshape(3, 3)


def _run(model, phases, steps, hz, amplitude):
    """(steps, nu) at-cap, the root height and whether the body is still up, per step, from the home keyframe."""
    data = mujoco.MjData(model)
    if model.nkey:
        mujoco.mj_resetDataKeyframe(model, data, 0)
    home_z = float(data.qpos[2])
    home_rot = _rotation(data.qpos[3:7])
    zs: list[float] = []
    upright: list[bool] = []

    def observe(model, data):
        zs.append(float(data.qpos[2]))
        tilt = (_rotation(data.qpos[3:7]) @ home_rot.T)[2, 2]
        upright.append(bool(data.qpos[2] >= FALL_HEIGHT_FRACTION * home_z and tilt >= FALL_TILT_COS))

    hits = excite(model, data, steps, phases=phases, hz=hz, amplitude=amplitude, observe=observe)
    return hits, np.array(zs), np.array(upright, dtype=bool)


def _fraction(hits: np.ndarray) -> np.ndarray:
    if not len(hits):
        return np.full(hits.shape[1], np.nan)
    fractions: np.ndarray = hits.sum(axis=0, dtype=np.float64) / len(hits)
    return fractions


def measure(model_id: ModelId, hz=GAIT_HZ, amplitude=GAIT_AMPLITUDE, seconds=DEFAULT_SECONDS) -> PlantSaturation:
    """Measure *model_id*'s plant: home-control settle, gait, the gait's standing phase, bounded vs unbounded height."""
    # Load from the MJCF path so its relative texture and mesh references resolve.
    model = mujoco.MjModel.from_xml_path(str(model_id.asset_path(ENVIRONMENTS_ROOT)))
    names = tuple(
        mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, i) or f"actuator[{i}]" for i in range(model.nu)
    )
    # The legs come from the env's morphology, matched to this model by actuator name.
    env = env_class(model_id)()
    try:
        unwrapped = getattr(env, "unwrapped", env)
        env_phases = env_leg_phases(unwrapped, model_id)
        by_name = {
            mujoco.mj_id2name(unwrapped.model, mujoco.mjtObj.mjOBJ_ACTUATOR, i): env_phases[i]
            for i in range(unwrapped.model.nu)
        }
    finally:
        env.close()
    phases = np.array([by_name.get(name, np.nan) for name in names])
    steps = int(round(seconds / model.opt.timestep))
    home, _, _ = _run(model, None, steps, hz, amplitude)
    gait, z_bounded, upright = _run(model, phases, steps, hz, amplitude)
    fallen = np.flatnonzero(~upright)
    fall_step = int(fallen[0]) if fallen.size else None
    standing = gait if fall_step is None else gait[:fall_step]
    limited = model.actuator_forcelimited.copy()
    model.actuator_forcelimited[:] = False
    _, z_unbounded, _ = _run(model, phases, steps, hz, amplitude)
    model.actuator_forcelimited[:] = limited
    return PlantSaturation(
        model, names, steps, _fraction(home), _fraction(gait), _fraction(standing), fall_step, z_bounded, z_unbounded
    )


def randomization_note(model_id: ModelId) -> list[str]:
    """The per-episode actuator randomization the model's stage configs declare, one entry per setting."""
    found: dict[str, set[str]] = {}
    for path in sorted((REPOSITORY_ROOT / "configs" / model_id.species / model_id.embodiment).glob("*.toml")):
        try:
            table = tomllib.loads(path.read_text(encoding="utf-8"))
        except (OSError, tomllib.TOMLDecodeError):
            continue
        env_table = table.get("env", {})
        for key in RANDOMIZATION_KEYS:
            if env_table.get(key) is not None:
                found.setdefault(f"{key} = {env_table[key]}", set()).add(path.stem)
    return [f"{entry} ({', '.join(sorted(stages))})" for entry, stages in found.items()]


def _number(value: float) -> str:
    return f"{value:.4g}"


def report(model_id: ModelId, hz=GAIT_HZ, amplitude=GAIT_AMPLITUDE, seconds=DEFAULT_SECONDS) -> PlantSaturation:
    result = measure(model_id, hz=hz, amplitude=amplitude, seconds=seconds)
    model = result.model
    dt = model.opt.timestep
    servos = set(position_actuator_ids(model))
    fall = (
        f"falls at {result.fall_step * dt:.2f} s (step {result.fall_step})"
        if result.fall_step is not None
        else "stays up"
    )

    print(
        f"\n{model_id} actuator saturation over {seconds:g} s = {result.steps} steps of {dt:g} s "
        f"({hz} Hz, {amplitude:.0%} amplitude gait excitation about the home controls)"
    )
    print(f"under the gait the body {fall}; 'standing' is the gait column before the fall")
    print(f"{'actuator':36s} {'type':>5s} {'kp':>9s} {'cap':>9s} {'home':>7s} {'gait':>7s} {'standing':>8s}")
    for i in np.argsort(-result.gait, kind="stable"):
        if i in servos:
            kind, kp, cap = "servo", _number(model.actuator_gainprm[i, 0]), _number(model.actuator_forcerange[i, 1])
        elif not model.actuator_forcelimited[i]:
            kind, kp, cap = "motor", "-", f"g{_number(model.actuator_gear[i, 0])}"
        else:
            continue  # a force-limited actuator that is no position servo: none in the manifest's models
        print(
            f"{result.names[i]:36s} {kind:>5s} {kp:>9s} {cap:>9s} "
            f"{result.home[i]:7.1%} {result.gait[i]:7.1%} {result.standing[i]:8.1%}"
        )

    motors = [i for i in range(model.nu) if i not in servos and not model.actuator_forcelimited[i]]
    if motors:
        print(
            f"note: {len(motors)} torque motor(s) (type 'motor'; 'cap' is the gear, N·m per unit command) have no "
            f"force limit, so their columns are normalized-torque saturation, |ctrl| >= {CLIP_EPS} of the ctrlrange "
            f"half-span, which this open-loop excitation reaches only at amplitude 1 (here {amplitude:g}). A "
            "policy's torque saturation is the eval ledger's command saturation."
        )
    randomized = randomization_note(model_id)
    if randomized:
        print(
            "note: these are the nominal plant's numbers. Its stage configs randomize the servos per episode, "
            "in evaluation too: " + "; ".join(randomized) + ". A drawn force limit below 1 leaves less headroom "
            "than shown here."
        )
    rms = float(np.sqrt(np.mean((result.z_bounded - result.z_unbounded) ** 2)))
    print(f"root-z RMS divergence, bounded vs unbounded plant under identical commands: {rms:.4f} m")
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_model_id_argument(parser, default=DEFAULT_MODEL_IDS, what="measure")
    parser.add_argument(
        "--hz", type=float, default=GAIT_HZ, help=f"gait excitation cadence for every model (default {GAIT_HZ})"
    )
    parser.add_argument(
        "--seconds",
        type=float,
        default=DEFAULT_SECONDS,
        help=f"simulated length of each run, whatever the model's timestep (default {DEFAULT_SECONDS:g})",
    )
    return parser


def main(argv):
    parser = build_parser()
    args = parser.parse_args(argv)
    for model_id in parsed_model_ids(parser, args):
        report(model_id, hz=args.hz, seconds=args.seconds)


if __name__ == "__main__":
    main(sys.argv[1:])
