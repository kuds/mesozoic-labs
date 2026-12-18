"""A gate measurement, publication and replication answer different questions."""

import json

import pytest

from environments.shared.result_bundle import write_artifact_manifest
from environments.shared.result_scope import certification_fields, reported_run_kind, verified_delivery_labels
from notebook_support.drive_summary import scan_logs

from .result_bundle_helpers import VELOCIRAPTOR_MONGOLIENSIS, _complete_bundle


def _scope(*seeds, **overrides):
    runs = [{"run_id": str(i), "training_seed": seed} for i, seed in enumerate(seeds)]
    return certification_fields(
        **{
            "source": "training",
            "run_kind": "certify",
            "panel_passed": True,
            "deliverable": {
                "certified": True,
                "certification_seeds": 2,
                "replication": {"runs": runs, "count": len(runs)},
            },
            "publishable": True,
            **overrides,
        }
    )


@pytest.mark.parametrize(
    "args,status",
    [
        ({"source": "offline"}, "offline"),
        ({"source": "offline", "gate_kind": "walking_pilot_1"}, "pilot"),
        ({"excluded": "historical screen"}, "excluded"),
        ({"run_kind": "screen"}, "screen"),
        ({"run_kind": "quick_test"}, "quick_test"),
        ({"run_kind": None}, "ineligible"),
        ({"gate_kind": "none/v1"}, "pilot"),
    ],
)
def test_ineligible_panel_cannot_count_even_if_its_bundle_claims_replication(args, status):
    row = _scope(1, 2, **args)
    assert row["recorded_certified"] is True
    assert row["panel_passed"] is (None if args.get("gate_kind") == "none/v1" else True)
    assert row["certification_status"] == status
    assert not row["certification_eligible"] and not row["certified"] and not row["replicated"]
    assert row["provisional"] is None


def test_replication_uses_training_seeds_and_the_named_requirement():
    assert _scope(3)["certification_status"] == "provisional"
    assert _scope(3, required_seeds=1)["certification_status"] == "certified"
    assert not _scope(3, required_seeds=1)["replicated"]
    assert _scope(3, 4)["replicated"] and not _scope(3, 4)["provisional"]
    assert _scope(3, 4, required_seeds=3)["provisional"]
    assert not _scope(3, 3)["replicated"]
    assert not _scope(3, 4, publishable=False)["certified"]
    assert not _scope(3, 4, panel_passed=False)["certified"]
    assert not _scope(3, 4, deliverable=None)["certified"]


def test_unknown_source_tree_cannot_establish_a_certification_kind(tmp_path):
    assert reported_run_kind(tmp_path / "detached", {}) is None
    assert reported_run_kind(tmp_path / "ppo" / "legacy", {}) == "certify"
    assert reported_run_kind(tmp_path / "ppo" / "copied", {"run_kind": "screen"}) == "screen"


def test_drive_and_publication_join_numbered_stages_to_named_claims(tmp_path, stable_provenance):
    pytest.importorskip("pandas")
    run = VELOCIRAPTOR_MONGOLIENSIS.path(tmp_path) / "ppo" / "20261216_165502"
    paths, _, _ = _complete_bundle(run, algorithm="PPO", backend="stable-baselines3")
    summary = json.loads(paths["summary"].read_text(encoding="utf-8"))
    provenance = summary["provenance"]
    for field in ("deliverables", "selected_checkpoints"):
        provenance[field]["hold"] = provenance[field].pop("1")
    provenance["deliverables"]["locomote"] = provenance["deliverables"].pop("2")
    provenance["primary_deliverable"] = "locomote"
    paths["summary"].write_text(json.dumps(summary), encoding="utf-8")
    paths["provenance"].write_text(json.dumps(provenance), encoding="utf-8")
    write_artifact_manifest(run, status=summary["bundle_status"])

    scan = scan_logs(tmp_path)
    assert not scan.quarantined
    hold = next(row for row in scan.rows if row["stage"] == 1)
    assert hold["certified"]
    assert hold["bundle_recorded_primary_deliverable"] == "locomote"
    assert hold["bundle_primary_deliverable"] == "2"
    assert hold["bundle_certified_deliverables"] == "1, 2"
    checkpoint = provenance["selected_checkpoints"]["hold"]
    assert hold["selected_model_hash"] == checkpoint["model_hash"]
    assert hold["selected_normalization_hash"] == checkpoint["normalization_hash"]
    labels = verified_delivery_labels(run, scan.audits[str(run)])
    assert labels["1"].startswith(f"{hold['certification_status']}, 1 training seed")
