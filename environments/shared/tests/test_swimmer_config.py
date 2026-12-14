"""Check Hold defaults across all supported models and both swimming entry points."""

import pytest

from environments.shared import swimmer_config
from environments.shared.config import load_stage_config
from environments.shared.species_names import model_ids
from examples.shared.swimming import SPECIES


@pytest.mark.parametrize("model", model_ids(), ids=str)
def test_staged_hold_budget(model):
    assert load_stage_config(model, "hold")["curriculum_kwargs"]["timesteps"] == 11_000_000


@pytest.mark.parametrize("species", SPECIES)
def test_swimmer_hold_budget(species):
    assert swimmer_config.hold_timesteps(species) == 11_000_000


def test_hold_budget_comes_from_the_selected_species(tmp_path, monkeypatch):
    config = tmp_path / "swimmer_training.toml"
    monkeypatch.setattr(swimmer_config, "_CONFIG", config)
    config.write_text("[one.hold]\ntimesteps = 100\n[two.hold]\ntimesteps = 200\n")
    assert swimmer_config.hold_timesteps("two") == 200
    with pytest.raises(ValueError, match="missing.hold.timesteps"):
        swimmer_config.hold_timesteps("missing")


@pytest.mark.parametrize("value", ["true", "0", "-5", "1.5", '"10"'])
def test_invalid_hold_budget(tmp_path, monkeypatch, value):
    config = tmp_path / "swimmer_training.toml"
    monkeypatch.setattr(swimmer_config, "_CONFIG", config)
    config.write_text(f"[one.hold]\ntimesteps = {value}\n")
    with pytest.raises(ValueError, match="positive integer"):
        swimmer_config.hold_timesteps("one")
