"""Probe both swimming plants with scripted commands in still seawater.

Use the same completed-decision and physics-substep measurements as the
paired reports. The fin amplitudes are constant on the stroke clock.
Keuppia holds its forward jet and swings its tendon bend sinusoidally.
Stop on termination, a physics fault or the Hold time limit.

Usage::

    python -m examples.shared.swim_plant_report [SPECIES ...] [--seconds S] [--hz F] [--amplitude A]
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass

import numpy as np

from environments.shared.actuator_bounds import CLIP_EPS
from environments.shared.swimmer_config import FIN, SPECIES

from .swim_saturation import episode_saturation, jet_block, saturation_summary
from .swim_screen import DECISION_S

DEFAULT_SECONDS = 5.0
DEFAULT_HZ = 1.0
DEFAULT_AMPLITUDE = 0.8


@dataclass(frozen=True)
class SwimmerSaturation:
    """Shares at cap and peak absolute force commands in N where available."""

    species: str
    names: tuple[str, ...]
    kinds: tuple[str, ...]
    shares: np.ndarray
    peaks: np.ndarray
    decisions: int
    attempted_decisions: int
    seconds: float
    ended: str | None
    measurements: dict

    @property
    def interrupted_decisions(self) -> int:
        return self.attempted_decisions - self.decisions


def scripted_actions(species: str, decisions: int, hz: float, amplitude: float) -> np.ndarray:
    if species == FIN:
        return np.full((decisions, 4), amplitude, dtype=np.float32)
    actions = np.zeros((decisions, 4), dtype=np.float32)
    actions[:, 0] = amplitude
    actions[:, 3] = amplitude * np.sin(2 * np.pi * hz * np.arange(decisions) * DECISION_S)
    return actions


def measure(
    species: str, *, seconds: float = DEFAULT_SECONDS, hz: float = DEFAULT_HZ, amplitude: float = DEFAULT_AMPLITUDE
) -> SwimmerSaturation:
    from .swimming import SwimmingEnv

    if species not in SPECIES:
        raise ValueError(f"Unknown swimmer {species!r}; expected one of {SPECIES}")
    if not np.isfinite([seconds, hz, amplitude]).all() or seconds < DECISION_S or hz < 0 or abs(amplitude) > 1:
        raise ValueError("Use at least one decision, a nonnegative frequency and an amplitude in [-1, 1]")
    with SwimmingEnv(species, "hold", record_forces=True, on_episode=lambda trace: None) as env:
        env.reset(seed=0)
        model = env.model
        names = tuple(model.actuator(i).name for i in range(model.nu))
        planned = min(round(seconds / DECISION_S), env.max_steps)
        ended = None
        for action in scripted_actions(species, planned, hz, amplitude):
            _obs, _reward, terminated, truncated, info = env.step(action)
            if terminated or truncated:
                ended = (
                    "physics fault" if info["physics_failure"] else "severe departure" if terminated else "time limit"
                )
                break
        # Reset has no action. A fault leaves an attempted action with no closing sample.
        intervals = env.samples[1:]
        done = len(intervals)
        attempted = len(env.actions)
        trace = dict(
            species=species,
            action_names=env.action_names,
            decision_s=DECISION_S,
            timestep_s=float(model.opt.timestep),
            record_forces=True,
        )
        row = dict(decisions=done, **trace, **episode_saturation(trace, env.actions[:done], intervals))
    if species == FIN:
        kinds = ("servo",) * len(names)
        shares = np.array([row.get(f"{name}_force_cap_share", np.nan) for name in trace["action_names"]])
        peaks = np.full(len(names), np.nan)
    else:
        kinds = ("force",) * len(names)
        shares = np.array([row.get(f"{name}_force_command_saturated_share", np.nan) for name in names])
        peaks = np.array([row.get(f"{name}_peak_abs_command_N", np.nan) for name in names])
    return SwimmerSaturation(species, names, kinds, shares, peaks, done, attempted, done * DECISION_S, ended, row)


def report(
    species: str, *, seconds: float = DEFAULT_SECONDS, hz: float = DEFAULT_HZ, amplitude: float = DEFAULT_AMPLITUDE
):
    result = measure(species, seconds=seconds, hz=hz, amplitude=amplitude)
    row = result.measurements
    rate = round(1 / row["timestep_s"])
    print(f"\n{species} actuator saturation over {result.seconds:g} s ({result.decisions} completed decisions)")
    print(
        f"{result.attempted_decisions} attempted, {result.interrupted_decisions} interrupted, integration at {rate} Hz"
    )
    if result.ended:
        print(f"Stopped on {result.ended}.")
    if not result.decisions:
        print("No complete decisions to measure.")
        return result
    if species == FIN:
        print(f"All fin amplitudes held at {amplitude:g}. Torque cap threshold {CLIP_EPS}.")
        print(f"{'servo':24s} {'substeps at cap':>24s} {'decisions with any cap':>28s}")
    else:
        print(f"Forward jet at {amplitude:g}, arm bend at {hz:g} Hz. Force command threshold {CLIP_EPS}.")
        print(f"{'motor':24s} {'decisions at limit':>24s} {'peak / limit (N)':>28s}")
    for i in np.argsort(-result.shares, kind="stable"):
        name = result.names[i]
        if species == FIN:
            joint = row["action_names"][i]
            numerator = row[f"{joint}_force_cap_count"]
            denominator = row["physics_substeps"]
            touched = row[f"{joint}_force_cap_decision_count"]
            extra = f"{touched}/{result.decisions} ({row[f'{joint}_force_cap_decision_share']:.2%})"
        else:
            numerator = row[f"{name}_force_command_saturated_count"]
            denominator = result.decisions
            extra = f"{result.peaks[i]:.6g} / {row[f'{name}_command_limit_N']:g}"
        count = f"{numerator}/{denominator} ({result.shares[i]:.2%})"
        print(f"{name:24s} {count:>24s} {extra:>28s}")
    if species != FIN:
        print("\n".join(jet_block(saturation_summary([row]))))
    return result


def main(argv: list[str]) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("species", nargs="*", metavar="SPECIES", help=f"one or both of {', '.join(SPECIES)}")
    parser.add_argument("--seconds", type=float, default=DEFAULT_SECONDS)
    parser.add_argument("--hz", type=float, default=DEFAULT_HZ, help="Keuppia's arm-bend cadence")
    parser.add_argument("--amplitude", type=float, default=DEFAULT_AMPLITUDE)
    args = parser.parse_args(argv)
    if any(species not in SPECIES for species in args.species):
        parser.error(f"Expected one or both of {', '.join(SPECIES)}")
    for species in args.species or SPECIES:
        report(species, seconds=args.seconds, hz=args.hz, amplitude=args.amplitude)


if __name__ == "__main__":
    main(sys.argv[1:])
