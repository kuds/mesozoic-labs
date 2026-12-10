"""A T. rex hold stage trained end to end hands on the checkpoint its certificate's statistic chooses (decision D-D80).

One short hold run (256 PPO steps, a 260-step horizon, a two-seed certificate)
through ``train_base.train`` and the post-stage pipeline, so the real pieces
meet: the trainer's two in-training evaluations are reseeded with the run's
evaluation seed and roll the same episodes, the end-of-training hook rolls
each candidate on the six-heading selection grid from seed 2042 and records
the choice, ``select_handoff_checkpoint`` follows it, and the certificate on
seeds 3042- scores the chosen pair and is admitted with its choice.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from environments.shared.constants import HANDOFF_SELECTION_SEED_START, PUBLICATION_SEED_START
from environments.shared.curriculum.checkpoints import recorded_handoff_choice, select_handoff_checkpoint
from environments.shared.curriculum.stance_heading_gate import STANCE_HEADING_GATE_KIND, STANCE_HEADING_REPORT_JSON
from environments.shared.model_id import ModelId

TYRANNOSAURUS_REX = ModelId("tyrannosaurus_rex", "anatomical")
SEED = 5
SEEDS = 2


@pytest.fixture(scope="module")
def trained_stance(tmp_path_factory):
    pytest.importorskip("stable_baselines3")
    pytest.importorskip("torch")
    from environments.shared import train_base
    from environments.shared.config import load_all_stages
    from environments.shared.species_registry import get_species_config

    root = tmp_path_factory.mktemp("hold_choice")
    configs = load_all_stages(TYRANNOSAURUS_REX)
    config = configs[1]
    config["env_kwargs"]["max_episode_steps"] = 260  # the 200-step settle window and 60 judged steps
    config["ppo_kwargs"].update(n_steps=64, batch_size=64, n_epochs=1)
    config["curriculum_kwargs"].update(min_eval_episodes=SEEDS)
    train_base.train(
        get_species_config(TYRANNOSAURUS_REX),
        configs,
        1,
        total_timesteps=256,
        n_envs=1,
        seed=SEED,
        eval_freq=128,
        save_freq=1_000,
        verbose=0,
        algorithm="ppo",
        output_dir=str(root / "run"),
        use_tensorboard=False,
        post_eval_episodes=0,
        report_metrics=False,
        save_on_interrupt=False,
    )
    (stage_dir,) = [record.parent for record in (root / "run").rglob("stage_config.json")]
    return config, stage_dir


def test_training_records_the_handoff_the_certificates_statistic_chose(trained_stance):
    config, stage_dir = trained_stance
    models = stage_dir / "models"
    choice, problem = recorded_handoff_choice(models)
    assert problem is None and choice is not None
    assert choice["gate_kind"] == STANCE_HEADING_GATE_KIND
    names = [entry["name"] for entry in choice["candidates"]]
    assert names[:2] == ["robust_best_model", "best_model"] and names[-1].endswith("_final")
    assert choice["plan"]["seeds"] == [HANDOFF_SELECTION_SEED_START + index for index in range(SEEDS)]
    assert all(entry["key"] is not None for entry in choice["candidates"]), choice["candidates"]
    assert select_handoff_checkpoint(models)[0] == choice["selected"]


def test_every_in_training_evaluation_rolled_the_same_episodes(trained_stance):
    _config, stage_dir = trained_stance
    recorded = json.loads((stage_dir / "stage_config.json").read_text())
    assert recorded["run"]["evaluation_seed"] == SEED + 1000
    with (stage_dir / "eval_episodes.csv").open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    evaluations: dict[str, list[str]] = {}
    for row in rows:
        evaluations.setdefault(row["evaluation"], []).append(row["spawn_stance_width_change_m"])
    assert len(evaluations) == 2, sorted(evaluations)
    first, second = evaluations.values()
    assert len(first) == 30 and first == second
    assert len(set(first)) > 1  # the episodes differ from one another: one spawn per episode, every evaluation


def test_the_certificate_scores_the_chosen_pair_and_is_admitted_with_its_choice(trained_stance, monkeypatch):
    from environments.shared.reporting import generate_stage_artifacts, stage_artifacts
    from environments.shared.reporting.gates import stance_heading_report_refusals
    from environments.shared.result_bundle import sha256_file
    from environments.shared.species_registry import get_species_config

    config, stage_dir = trained_stance
    # The report-only probe battery (about 300 episodes after the verdict) is not what this test checks.
    monkeypatch.setattr(stage_artifacts, "_run_stance_probes", lambda **kwargs: None)
    generate_stage_artifacts(
        get_species_config(TYRANNOSAURUS_REX),
        config,
        1,
        "ppo",
        stage_dir,
        3,
        record_videos=False,
        generate_graphs=False,
    )
    report = json.loads((stage_dir / STANCE_HEADING_REPORT_JSON).read_text())
    assert report["seeds"] == [PUBLICATION_SEED_START + index for index in range(SEEDS)]
    name, stem, vecnorm = select_handoff_checkpoint(stage_dir / "models")
    assert report["handoff"]["checkpoint_sha256"] == sha256_file(Path(stem + ".zip"))
    assert report["handoff"]["normalization_sha256"] == sha256_file(Path(vecnorm))
    refusals = stance_heading_report_refusals(config["curriculum_kwargs"], report, stage=1, stage_dir=stage_dir)
    assert not any("handoff choice" in refusal or "was chosen" in refusal for refusal in refusals), refusals
    verdict = json.loads((stage_dir / "gate_verdict.json").read_text())
    assert verdict["passed"] is report["passed"]
