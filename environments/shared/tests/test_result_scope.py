"""A gate measurement, publication and replication answer different questions."""

import pytest

from environments.shared.result_scope import certification_fields, reported_run_kind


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
