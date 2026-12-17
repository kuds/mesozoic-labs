"""Plant-level actuator saturation for the two marine swimmers under a scripted excitation (report only).

The swimmers' counterpart of ``environments/shared/scripts/actuator_saturation_report.py``,
which covers the species manifest's land models only. Each swimmer runs in
still seawater (``SwimmingEnv``, its Hold behavior at the 4 ms operating
timestep, with ``record_forces``) under a scripted command for a fixed number
of seconds, through its own control map, so the plant sees what a policy's
command produces:

* **Nanaimoteuthis**: its four fin actions are stroke amplitudes
  (``hold.fin_targets`` oscillates them on the stroke clock), so they are held
  at ``amplitude`` on both fins. Its four position servos are force-limited:
  a servo is at its cap when ``|F| >= 0.999`` of its forcerange end
  (``actuator_bounds.at_cap``, the land report's predicate), counted per
  physics substep.
* **Keuppia**: the forward jet is held at ``amplitude`` and the arm bend
  swings ``amplitude * sin(2 pi hz t)``. Its six torque motors have no force
  limit, so a motor is at its cap when its command reaches 0.999 of its limit
  (normalized torque, ``keuppia_levante.swim.normalized_motor_commands``),
  counted per decision.

The run stops early if the episode ends (a Hold limit or a physics fault),
and the output says when. Nothing here feeds a reward, task or gate.

Usage::

    python -m examples.shared.swim_plant_report [SPECIES ...] [--seconds S] [--hz F] [--amplitude A]
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass

import mujoco
import numpy as np

from environments.shared.actuator_bounds import CLIP_EPS

SPECIES = ("nanaimoteuthis_haggarti", "keuppia_levante")
DEFAULT_SECONDS = 5.0
DEFAULT_HZ = 1.0
DEFAULT_AMPLITUDE = 0.8


@dataclass(frozen=True)
class SwimmerSaturation:
    """Per actuator, its share at the cap and its peak load, and how the run ended."""

    species: str
    names: tuple[str, ...]
    kinds: tuple[str, ...]
    shares: np.ndarray
    peaks: np.ndarray
    decisions: int
    seconds: float
    ended: str | None


def _actions(species: str, decisions: int, hz: float, amplitude: float, decision_s: float) -> np.ndarray:
    t = np.arange(decisions) * decision_s
    if species == "nanaimoteuthis_haggarti":
        return np.full((decisions, 4), amplitude)
    actions = np.zeros((decisions, 4))
    actions[:, 0] = amplitude
    actions[:, 3] = amplitude * np.sin(2 * np.pi * hz * t)
    return actions


def measure(
    species: str, *, seconds: float = DEFAULT_SECONDS, hz: float = DEFAULT_HZ, amplitude: float = DEFAULT_AMPLITUDE
) -> SwimmerSaturation:
    from .swim_observation import DECISION_S
    from .swimming import SwimmingEnv

    if species not in SPECIES:
        raise ValueError(f"Unknown swimmer {species!r}; expected one of {SPECIES}")
    planned = int(round(seconds / DECISION_S))
    actions = _actions(species, planned, hz, amplitude, DECISION_S)
    with SwimmingEnv(species, "hold", record_forces=True, on_episode=lambda trace: None) as env:
        env.reset(seed=0)
        model = env.model
        names = tuple(mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, i) for i in range(model.nu))
        limited = model.actuator_forcelimited.astype(bool)
        ended = None
        done = 0
        for action in actions:
            _obs, _reward, terminated, truncated, info = env.step(action.astype(np.float32))
            done += 1
            if terminated or truncated:
                ended = info.get("first_failure") or ("hold limit" if terminated else "time limit")
                break
        samples = env.samples[-done:] if done else []
    if species == "keuppia_levante":
        from examples.keuppia_levante.swim import MOTOR_NAMES, normalized_motor_commands

        if tuple(names) != MOTOR_NAMES:
            raise ValueError("Keuppia's motors changed order: update normalized_motor_commands")
        commands = np.abs(normalized_motor_commands(actions[:done]))
        shares = (commands >= CLIP_EPS).mean(axis=0) if done else np.full(model.nu, np.nan)
        peaks = commands.max(axis=0) if done else np.full(model.nu, np.nan)
        kinds = tuple("motor" for _ in names)
    else:
        shares = np.array([np.mean([s.get(f"{n}_force_cap_share", np.nan) for s in samples]) for n in names])
        peaks = np.full(model.nu, np.nan)  # the force cap share is all SwimmingEnv records per actuator
        kinds = tuple("servo" if limited[i] else "motor" for i in range(model.nu))
    return SwimmerSaturation(species, names, kinds, shares, peaks, done, done * DECISION_S, ended)


def report(
    species: str, *, seconds: float = DEFAULT_SECONDS, hz: float = DEFAULT_HZ, amplitude: float = DEFAULT_AMPLITUDE
):
    result = measure(species, seconds=seconds, hz=hz, amplitude=amplitude)
    if species == "nanaimoteuthis_haggarti":
        excitation = f"all four fin amplitudes held at {amplitude:g} (the stroke oscillates them)"
        what = f"share of physics substeps at |F| >= {CLIP_EPS} of the forcerange"
    else:
        excitation = f"forward jet held at {amplitude:g}, arm bend {amplitude:g} sin(2 pi {hz:g} Hz t)"
        what = f"share of decisions whose command reaches {CLIP_EPS} of the motor's limit (normalized torque)"
    ended = f"the episode ended at {result.seconds:.1f} s ({result.ended})" if result.ended else "it ran to the end"
    print(f"\n{species} actuator saturation over {result.seconds:g} s ({result.decisions} decisions): {excitation}")
    print(f"{what}; {ended}")
    print(f"{'actuator':24s} {'type':>5s} {'at cap':>8s} {'peak':>7s}")
    for i in np.argsort(-np.nan_to_num(result.shares, nan=-1.0), kind="stable"):
        peak = "-" if not np.isfinite(result.peaks[i]) else f"{result.peaks[i]:.3f}"
        print(f"{result.names[i]:24s} {result.kinds[i]:>5s} {result.shares[i]:8.1%} {peak:>7s}")
    return result


def main(argv: list[str]) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("species", nargs="*", choices=SPECIES, help="default: both")
    parser.add_argument("--seconds", type=float, default=DEFAULT_SECONDS)
    parser.add_argument("--hz", type=float, default=DEFAULT_HZ, help="Keuppia's arm-bend cadence")
    parser.add_argument("--amplitude", type=float, default=DEFAULT_AMPLITUDE)
    args = parser.parse_args(argv)
    for species in args.species or SPECIES:
        report(species, seconds=args.seconds, hz=args.hz, amplitude=args.amplitude)


if __name__ == "__main__":
    main(sys.argv[1:])
