"""Run one-factor buoyancy and translational drag probes on fresh Hold models."""

import csv
import sys

import numpy as np

from environments.shared.hold_timing import SWIM_TIMESTEPS_S
from environments.shared.swimmer_config import FIN, SPECIES

from .swim_plant_report import DEFAULT_AMPLITUDE, DEFAULT_HZ, DEFAULT_SECONDS, scripted_actions
from .swim_screen import DECISION_S
from .train_marine import Task

DECISIONS = round(DEFAULT_SECONDS / DECISION_S)


def cases(species):
    """Multipliers relative to the compiled species model. Weight ×1 is the reference."""
    for factor in (1, 0, 0.5, 2):
        yield "weight", factor
    if species != FIN:
        yield "weight", 10  # 0.5% at today's setting, below the jet's static hover ceiling.
    for group in ("hull", "arms", "fins") if species == FIN else ("hull", "arms"):
        for factor in (0.8, 1.2):
            yield group, factor


def perturb(model, species, group, factor):
    """Apply exactly one probe to a fresh model before reset. Leave added inertia intact."""
    if species not in SPECIES or (group, factor) not in cases(species):
        raise ValueError("Unknown swimmer sensitivity case")
    if group == "weight":
        support = model.body_gravcomp[1:]
        support[:] = 1 - factor * (1 - support)
        return

    active = model.geom_fluid[:, 0] > 0
    hull = active & (model.geom_bodyid == model.body("mantle").id)
    fins = np.zeros(model.ngeom, dtype=bool)
    if species == FIN:
        for side in ("left", "right"):
            fins[model.geom(f"{side}_blade").id] = True
    selected = {"hull": hull, "fins": fins, "arms": active & ~hull & ~fins}[group]
    # MuJoCo ellipsoid blunt and slender drag only. Keep angular drag and lift fixed.
    model.geom_fluid[selected, 1:3] *= factor


def probe(env, policy, *, seed, decisions):
    """Use the environment's own limits. Preserve the last valid state on a physics fault."""
    if not 1 <= decisions <= env.max_steps:
        raise ValueError("Probe must fit within one Hold episode")
    obs, info = env.reset(seed=seed)
    completed = 0
    for step in range(decisions):
        obs, _, terminated, truncated, info = env.step(policy(obs, step))
        completed += int(not info["physics_failure"])
        if terminated or truncated:
            break
    return dict(
        reset_seed=seed,
        timestep_s=env.model.opt.timestep,
        requested_s=decisions * DECISION_S,
        completed_s=completed * DECISION_S,
        **{
            key: info[key]
            for key in (
                "vertical_m",
                "drift_m",
                "tilt_deg",
                "peak_vertical_m",
                "peak_drift_m",
                "peak_tilt_deg",
                "first_failure",
                "first_failure_s",
                "physics_failure",
            )
        },
    )


def trials(species, group, factor, *, seed=9001, decisions=DECISIONS):
    actions = scripted_actions(species, decisions, DEFAULT_HZ, DEFAULT_AMPLITUDE)
    zero = np.zeros(4, dtype=np.float32)
    for dt in SWIM_TIMESTEPS_S:
        with Task(species).factory(timestep_s=dt) as env:
            model = env.model
            perturb(model, species, group, factor)
            weight = -model.opt.gravity[2] * (model.body_mass @ (1 - model.body_gravcomp))
            for name, policy in (("zero", lambda obs, i: zero), ("scripted", lambda obs, i: actions[i])):
                yield dict(
                    species=species,
                    group=group,
                    factor=factor,
                    weight_N=weight,
                    policy=name,
                    **probe(env, policy, seed=seed, decisions=decisions),
                )


def main():
    writer = None
    for species in SPECIES:
        for group, factor in cases(species):
            for row in trials(species, group, factor):
                if writer is None:
                    writer = csv.DictWriter(sys.stdout, fieldnames=list(row))
                    writer.writeheader()
                writer.writerow(row)


if __name__ == "__main__":
    main()
