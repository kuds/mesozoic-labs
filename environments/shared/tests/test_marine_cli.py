"""Check the swimming CLI's timestep selection without starting a full training run."""

from unittest.mock import Mock

import pytest

from environments.shared import swimmer_config
from examples.nanaimoteuthis_haggarti import heading_pilot
from examples.shared import train_marine


@pytest.mark.parametrize("species", train_marine.SPECIES)
@pytest.mark.parametrize(
    ("options", "expected"),
    [
        ([], 11_000_000),
        (["--behavior", "hold"], 11_000_000),
        (["--behavior", "hold", "--timesteps", "32"], 32),
        (["--behavior", "locomote"], 5120),
        (["--behavior", "follow_direction"], 5120),
        (["--behavior", "recover"], 5120),
    ],
)
def test_swimming_timesteps(tmp_path, monkeypatch, species, options, expected):
    budget = Mock(wraps=swimmer_config.hold_timesteps)
    monkeypatch.setattr(swimmer_config, "hold_timesteps", budget)
    train = Mock(return_value=tmp_path / "policy.zip")
    monkeypatch.setattr(train_marine, "train", train)
    monkeypatch.setattr(train_marine, "screen", Mock(return_value={"policy": {"passed_both": 0}}))
    monkeypatch.setattr(train_marine.Task, "report", Mock(return_value={"selected": None}))

    train_marine.main([species, "--output", str(tmp_path), *options])

    assert train.call_args.args[1] == expected
    if expected == 11_000_000:
        budget.assert_called_once_with(species)
    else:
        budget.assert_not_called()


@pytest.mark.parametrize(
    "options", [["--behavior", "heading_pilot"], ["--behavior", "heading_pilot", "--motion-dir", "traces"]]
)
def test_heading_pilot_keeps_short_default(monkeypatch, options):
    run = Mock()
    monkeypatch.setattr(heading_pilot, "run", run)

    train_marine.main([train_marine.FIN, *options])

    assert run.call_args.args[0].timesteps == 4096
    assert run.call_args.args[0].record_forces is False


def test_motion_output_never_selects_the_heading_pilot_implicitly(monkeypatch, capsys):
    monkeypatch.setattr(heading_pilot, "run", lambda *_: pytest.fail("implicit heading pilot"))
    with pytest.raises(SystemExit) as exc:
        train_marine.main([train_marine.FIN, "--motion-dir", "traces"])
    assert exc.value.code == 2
    assert "require --behavior heading_pilot" in capsys.readouterr().err
