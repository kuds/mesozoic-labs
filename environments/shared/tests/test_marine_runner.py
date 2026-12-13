"""The notebook can check a swimmer configuration before Colab fetches its assets."""

import pytest

from examples.shared import swimming
from notebooks import marine_training
from notebooks.sb3_training import TrainingConfig


def test_sparse_checkout_choices_match_trainer():
    assert marine_training.SPECIES == swimming.SPECIES
    assert marine_training.BEHAVIORS == swimming.BEHAVIORS


@pytest.mark.parametrize(
    ("changes", "setting"),
    [
        ({"n_envs": 8}, "N_ENVS"),
        ({"quick_test": True}, "QUICK_TEST"),
        ({"run_id": "repeat"}, "RUN_ID"),
        ({"trunk_from": "other-run"}, "TRUNK_FROM"),
        ({"manual_timesteps": 200}, "MANUAL_TIMESTEPS"),
        ({"decisions": 0, "checkpoint": " "}, "CHECKPOINT"),
        ({"decisions": -1}, "DECISIONS"),
        ({"decisions": 1.5}, "DECISIONS"),
        ({"checkpoint_every": -1}, "CHECKPOINT_EVERY"),
        ({"workers": 0}, "WORKERS"),
        ({"record_forces": "false"}, "RECORD_FORCES"),
        ({"seed": -1}, "SEED"),
        ({"eval_seeds": ""}, "EVAL_SEEDS"),
        ({"eval_seeds": "1 -2"}, "EVAL_SEEDS"),
        ({"eval_seeds": "1 01"}, "EVAL_SEEDS"),
        ({"eval_seeds": "3,4"}, "EVAL_SEEDS"),
        ({"eval_seeds": "3 4", "seed": 4}, "EVAL_SEEDS"),
        ({"mode": "view"}, "Viewing reports"),
    ],
)
def test_invalid_launch_fails_before_sparse_checkout(tmp_path, changes, setting):
    config = TrainingConfig(species=swimming.SPECIES[0], embodiment="anatomical", behavior="hold", **changes)
    with pytest.raises(ValueError, match=setting):
        marine_training.train(tmp_path, tmp_path / "logs", config, in_colab=False)
    assert not list(tmp_path.iterdir())


def test_checkpoint_only_can_replay_training_seed(tmp_path, monkeypatch):
    config = TrainingConfig(
        species=swimming.SPECIES[1],
        embodiment="anatomical",
        behavior="follow_direction",
        seed=123,
        auto_disconnect=False,
        decisions=0,
        checkpoint=" /saved run/model.zip ",
        checkpoint_every=0,
        workers=1,
        eval_seeds="123   456",
        record_forces=False,
    )
    calls = []
    monkeypatch.setattr(marine_training, "ensure_sources", lambda *args, **kwargs: None)
    monkeypatch.setattr(marine_training, "run_swimming", lambda *args: calls.append(args))
    output = marine_training.train(tmp_path, tmp_path / "logs", config, in_colab=False)

    [(root, result, args)] = calls
    assert root == tmp_path and result == output
    assert output.parent == tmp_path / "logs" / "marine" / config.species / config.behavior
    assert args[args.index("--timesteps") + 1] == "0"
    assert args[args.index("--checkpoint") + 1] == "/saved run/model.zip"
    assert args[args.index("--checkpoint-every") + 1] == "0"
    assert args[args.index("--workers") + 1] == "1"
    i = args.index("--eval-seeds")
    assert args[i + 1 : i + 3] == ["123", "456"]
    assert "--record-forces" not in args
