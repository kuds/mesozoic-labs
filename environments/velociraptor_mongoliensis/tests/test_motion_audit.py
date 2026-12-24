"""Ground clearance uses the skinned surface and keeps the physics trajectory intact."""

import hashlib
import json
from argparse import Namespace
from xml.etree import ElementTree

from environments.velociraptor_mongoliensis.anatomical.env import VelociraptorMongoliensisAnatomicalEnv
from environments.velociraptor_mongoliensis.scripts.audit_motion import run


def test_skin_probe_measures_foot_without_changing_stance(tmp_path):
    args = Namespace(mode="stand", noise=0.0, xml=None, seconds=0.2, warmup=0.1, skin_clearance=False)
    unprobed = run(args, 0)
    args.skin_clearance = True
    probed = run(args, 0)
    skin = probed.pop("min_rendered_skin_floor_clearance_m")
    assert probed == unprobed
    # The sickle claw is held up, 36.8 mm over the floor at its lowest. The small first toe hangs beside the end of the
    # foot and points down and forward (Norell & Makovicky 1997, Fig. 6), so its claw ends 7.1 mm over the floor. In the
    # skin of physics r6 that toe sat higher than the sickle claw's tip.
    assert skin["ungual_II_horn"] > 0.03
    assert 0.004 < skin["hallux_claw_horn"] < 0.01
    assert skin["hallux_scale"] > 0.02
    assert skin["digit_II_scale"] > 0.01
    for name in ("ball_scale", "digit_3_scale", "digit_4_scale", "ungual_3_horn", "ungual_4_horn"):
        assert abs(skin[name]) < 0.01

    tree = ElementTree.parse(VelociraptorMongoliensisAnatomicalEnv.MODEL_PATH)
    for parent in tree.iter():
        for element in parent.findall("skin"):
            parent.remove(element)
    args.xml = tmp_path / "skinless.xml"
    tree.write(args.xml)
    assert run(args, 0)["min_rendered_skin_floor_clearance_m"] == {}


def test_the_motion_record_is_of_this_model():
    """data/reference_validation.json once stayed behind when the model changed, and nothing noticed."""
    path = VelociraptorMongoliensisAnatomicalEnv.MODEL_PATH
    record = json.loads((path.parents[2] / "data/reference_validation.json").read_text(encoding="utf-8"))
    assert record["model_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
