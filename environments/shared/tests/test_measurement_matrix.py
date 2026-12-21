"""One named raw-to-report check per shipped model and task, on every Python CI version."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import pytest

from environments.shared.model_id import ModelId
from environments.shared.species_names import model_ids
from environments.shared.stage_manifest import load_stage_manifest
from environments.shared.swimmer_config import BEHAVIORS, SPECIES

# Keep the actual observations in CI failure messages for the helper modules too.
pytest.register_assert_rewrite(
    *(f"{__package__}.measurement_{name}" for name in ("hold", "command", "recovery", "swim"))
)

LAND = [(model, entry.id) for model in model_ids() for entry in load_stage_manifest(model).stages]
SWIM = [(ModelId(species, "anatomical"), stage) for species in SPECIES for stage in BEHAVIORS]


def test_measurement_inventory() -> None:
    """Catch lost cases even if a manifest drops a stage, and require review of new tasks."""
    assert len(set(LAND + SWIM)) == len(LAND) + len(SWIM)
    assert Counter(stage for _, stage in LAND) == {"hold": 9, "locomote": 9, "follow_direction": 9, "recover": 9}
    assert Counter(stage for _, stage in SWIM) == {"hold": 2, "locomote": 2, "follow_direction": 2, "recover": 2}


@pytest.mark.parametrize(
    ("model", "stage"),
    [pytest.param(model, stage, id=f"land-{stage}-{model.anchor}") for model, stage in LAND],
)
def test_land_measurement(model: ModelId, stage: str, tmp_path: Path) -> None:
    if stage == "hold":
        from .measurement_hold import check_hold

        check_hold(model, stage, tmp_path)
    elif stage == "recover":
        from .measurement_recovery import check_recovery

        check_recovery(model, stage, tmp_path)
    elif stage in {"locomote", "follow_direction"}:
        from .measurement_command import check_command

        check_command(model, stage, tmp_path)
    else:
        pytest.fail(f"Missing measurement check for {model} {stage}")


@pytest.mark.parametrize(
    ("model", "stage"),
    [pytest.param(model, stage, id=f"swim-{stage}-{model.anchor}") for model, stage in SWIM],
)
def test_swimmer_measurement(model: ModelId, stage: str, tmp_path: Path) -> None:
    from .measurement_swim import check_swim

    check_swim(model, stage, tmp_path)
