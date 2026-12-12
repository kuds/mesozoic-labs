"""The initial hold comparison must cover the intended checkpoint and panel."""

import pytest

from hardware.triceratops_build.validation60 import hold_eval, train_hold


def test_report_requires_complete_panel_and_final_checkpoint(tmp_path):
    folder = tmp_path / "support-71"
    folder.mkdir()
    rows = [
        dict(seed=seed, push_N=force, steps=train_hold.STEPS, seconds=12, passed=True)
        for force in hold_eval.FORCES
        for seed in hold_eval.SEEDS
    ]
    path = folder / "eval.csv"
    train_hold.write_table(path, rows[:-1])
    with pytest.raises(RuntimeError, match="Incomplete evaluation"):
        train_hold.evaluated_rows(tmp_path, "support", 71)
    train_hold.write_table(path, [*rows[:-1], dict(rows[-1], steps=8192)])
    with pytest.raises(RuntimeError, match="stale"):
        train_hold.evaluated_rows(tmp_path, "support", 71)

    # Keep a failed early termination in the comparison.
    train_hold.write_table(path, [*rows[:-1], dict(rows[-1], seconds=0.3, passed=False)])
    result = train_hold.evaluated_rows(tmp_path, "support", 71)
    assert len(result) == 18 and result[-1]["passed"] == "False"
    assert result[-1]["arm"] == "support" and result[-1]["train_seed"] == 71
