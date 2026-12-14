"""Verify the map on the Allosaurus motor interface and observation layout."""

from environments.shared.model_id import ModelId
from environments.shared.plant_contract import current_plant_identity
from environments.shared.symmetry import MirrorMap

MODEL = ModelId("allosaurus_fragilis", "anatomical")


def test_map_binds_ten_motors_two_passive_tail_joints_and_command():
    mapping = MirrorMap.load(MODEL, current_plant_identity(MODEL))
    assert mapping.action.perm.tolist() == [*range(5, 10), *range(5)]
    assert mapping.action.sign.tolist() == [-1, 1, 1, 1, 1] * 2
    obs = mapping.obs
    assert obs.dim == 41
    for j in (0, 1, 12, 13):
        assert obs.perm[j] == j and obs.sign[j] == -1
    assert obs.perm[36:].tolist() == [37, 36, 38, 39, 40]
    assert obs.sign[36:].tolist() == [1, 1, 1, -1, -1]
