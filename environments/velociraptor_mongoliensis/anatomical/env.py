"""The anatomical Velociraptor mongoliensis (decision D-D33).

Everything the species' embodiments share is
:class:`~environments.velociraptor_mongoliensis.base_env.VelociraptorMongoliensisEnv`;
this class adds what is this model's own.  ``environments/__init__.py``
registers it with Gymnasium from the species manifest.
"""

from __future__ import annotations

from environments.shared.model_id import ModelId
from environments.shared.paths import ENVIRONMENTS_ROOT
from environments.velociraptor_mongoliensis.base_env import VelociraptorMongoliensisEnv


class VelociraptorMongoliensisAnatomicalEnv(VelociraptorMongoliensisEnv):
    """Velociraptor mongoliensis, the anatomical model."""

    embodiment = "anatomical"
    MODEL_PATH = ModelId("velociraptor_mongoliensis", "anatomical").asset_path(ENVIRONMENTS_ROOT)
    #: The floor-truth foot registry entry (``gait/morphology.py``): the geoms
    #: a flat, loaded foot stands on, the sole and the foot's reference site,
    #: as name templates.  Since physics r5 each foot stands on its MTP pad
    #: (on the metatarsus) and its passive digits III and IV, each with its
    #: own touch site, so the generic rule finds all three, and with them the
    #: metatarsus shaft capsule, which hangs off the pad's body and is dropped
    #: here.  Digit II's phalanges and its sickle claw are visual (contype /
    #: conaffinity 0; the claw since physics r6, which removed its prey-only
    #: 2/2 collision), so the rule never takes them.  The shaft ends 8 mm
    #: short of the MTP joint and sits 11.6 mm clear of the floor at home, and
    #: stays clear at and near the stance (every live step at action noise 0.3
    #: on the hold config, 100 seeds); only in a collapse does it load the
    #: floor (at action noise 1.0, 10 of 12155 live steps of 300 seeds, at most
    #: 59 N), which this floor truth then leaves out and the pad's touch
    #: channel counts as far as the contact falls inside the pad's touch site.
    #: The statue stands on pad / d3 / d4 at 0.328 / 0.339 / 0.333 of each
    #: foot's load since physics r7 (40-episode means over steps 100-999, the
    #: hold config, seeds 3042-3081; r5 0.300 / 0.357 / 0.343; r4 stood on
    #: d3 / d4 / metatarsus at 0.540 / 0.176 / 0.284), every site loaded on
    #: every one of those steps (at least 9.4 N).  No sole: the pad is a rounded
    #: capsule, as the animal's ("a large, rounded metatarsophalangeal pad",
    #: Xing et al. 2013), not a box, so the raptor keeps the padless paths
    #: (support-geom duty and coverage, no sole flatness or box centre of
    #: pressure).  The reference site is ``{s}_foot``, the pad's, which leads
    #: the touch group.
    FOOT_SUPPORT = {
        "support": ("{s}_mtp_pad", "{s}_toe_d3_geom", "{s}_toe_d4_geom"),
        "sole": None,
        "foot_site": "{s}_foot",
    }
    #: The digest snapshot's reward probe: the roll's action-noise amplitude,
    #: and no success-probe effector, as the species declares no SUCCESS_KEYS
    #: since the strike was removed with the hunt (decision D-D59).
    #: The amplitude is half the largest that keeps every stage up for the
    #: roll's 300 steps (reset seed 1042, action seed 7; no stage pushes):
    #: 0.22 on the physics-r7 plant, where 0.24 tilts over at step 289 on both
    #: stages, hold and locomote (amplitudes 0.02-0.60 by 0.02), so 0.11.  On
    #: r5 and r6 it was 0.26, so 0.13 (r4: 0.1).
    REWARD_PROBE = (0.11,)
