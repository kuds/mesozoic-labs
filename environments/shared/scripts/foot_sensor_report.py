"""Cross-check foot touch sensors against ``mj_contactForce`` and body weight.

A touch sensor misses contacts on child bodies. On a settled animal standing
on a horizontal floor, the grouped foot sensors should sum to the vertical
floor reaction, which should equal the animal's weight. Use the animal's
subtree for both the contact selection and weight to exclude scenery.

Usage (``--model-id`` repeats; with none, every model in the species manifest)::

    python environments/shared/scripts/foot_sensor_report.py
    python environments/shared/scripts/foot_sensor_report.py \
        --model-id tyrannosaurus_rex anatomical --model-id brachiosaurus_altithorax anatomical
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

if (_repo_root := str(Path(__file__).resolve().parents[3])) not in sys.path:
    sys.path.insert(0, _repo_root)

from environments.shared.config import build_env
from environments.shared.floor_contact.morphology import Morphology
from environments.shared.floor_contact.reduction import classify_floor_contacts
from environments.shared.model_id import ModelId
from environments.shared.species_names import add_model_id_argument, model_ids, parsed_model_ids


def _floor_vertical_force(env, morphology: Morphology) -> tuple[float, int]:
    """Measure the force on the animal directly from MuJoCo, independently of the sensors."""
    import mujoco

    contacts = env.data.contact
    other, on_floor, _, _ = classify_floor_contacts(morphology, contacts.geom)
    indices = np.flatnonzero(on_floor)
    force = np.empty(6)
    total = 0.0
    for i in indices:
        mujoco.mj_contactForce(env.model, env.data, i, force)
        contact = contacts[i]
        vertical = float((contact.frame.reshape(3, 3).T @ force[:3])[2])
        # MuJoCo reports the force on geom2. Reverse it when the animal is geom1.
        total += vertical if contact.geom2 == other[i] else -vertical
    return total, len(indices)


def report(model_id: ModelId, settle_steps: int = 200) -> dict:
    with build_env(model_id, 1, reset_noise_scale=0.0) as env:
        env.reset(seed=0)
        zero = np.zeros(env.action_space.shape)
        for _ in range(settle_steps):
            env.step(zero)

        morphology = Morphology.from_env(env, model_id)
        sensors = sum(env._foot_contact_forces())
        contact, n_contacts = _floor_vertical_force(env, morphology)
        weight = morphology.body_weight_n
        return {
            **model_id.record(),
            "sensor_total_n": sensors,
            "contact_total_n": contact,
            "n_floor_contacts": n_contacts,
            "animal_weight_n": weight,
            "sensor_over_contact": sensors / contact if contact else None,
            "contact_over_weight": (contact / weight) if weight else None,
        }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    # The panel of today: every model the manifest lists (decision D-D33).
    add_model_id_argument(parser, default=model_ids(), what="check")
    parser.add_argument("--settle-steps", type=int, default=200)
    args = parser.parse_args()

    print(f"{'model':36} {'sensors':>10} {'contact':>10} {'weight':>10} {'sens/con':>9} {'con/wt':>8}")
    bad = []
    for model_id in parsed_model_ids(parser, args):
        r = report(model_id, args.settle_steps)
        soc = "  n/a" if r["sensor_over_contact"] is None else f"{r['sensor_over_contact']:9.3f}"
        cow = "  n/a" if r["contact_over_weight"] is None else f"{r['contact_over_weight']:8.3f}"
        print(
            f"{str(model_id):36} {r['sensor_total_n']:10.1f} {r['contact_total_n']:10.1f} {r['animal_weight_n']:10.1f} {soc} {cow}"
        )
        if r["sensor_over_contact"] is None or r["contact_over_weight"] is None:
            bad.append(f"{model_id}: zero floor reaction or weight prevents the cross-check")
            continue
        if not 0.95 <= r["sensor_over_contact"] <= 1.05:
            bad.append(f"{model_id}: touch sensors see {r['sensor_over_contact']:.1%} of measured floor contact")
        if not 0.95 <= r["contact_over_weight"] <= 1.05:
            bad.append(f"{model_id}: floor reaction is {r['contact_over_weight']:.1%} of body weight")

    if bad:
        print("\nFAILED invariants:")
        for line in bad:
            print(f"  {line}")
        return 1
    print("\nAll models: touch sensors agree with mj_contactForce, and floor reaction equals body weight.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
