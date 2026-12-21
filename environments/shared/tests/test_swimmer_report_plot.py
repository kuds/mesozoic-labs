"""Check the labels and values behind the swimmer report figures, without a display."""

import numpy as np
import pytest

from examples.nanaimoteuthis_haggarti import report_plot

pytest.importorskip("matplotlib")


def _checkpoint(step):
    # The starts passing at 2 ms and 1 ms are different, despite equal marginal counts.
    return dict(
        total_decisions=step, trials=2, passed_2ms=1, passed_1ms=1, passed_both=0, mean_hold_s=4.1, worst_hold_s=3.2
    )


def test_report_preserves_matched_counts_and_pools_valid_intervals(tmp_path, monkeypatch):
    earlier, latest = _checkpoint(512), _checkpoint(1024)
    latest["selected"] = True
    trial = dict(
        task="hold", phase="policy", total_decisions=1024, timestep_s=0.002, decisions=3, left_flap_force_cap_share=0.0
    )
    episodes = [
        trial,
        dict(trial, decisions=1, left_flap_force_cap_share=1.0),
        dict(trial, decisions=0, left_flap_force_cap_share=None),
        dict(trial, phase="zero", left_flap_force_cap_share=1.0),
        dict(trial, total_decisions=512, left_flap_force_cap_share=1.0),
    ]
    learning = [
        dict(total_decisions="1024", explained_variance=""),
        dict(total_decisions="512", explained_variance="-0.1"),
    ]
    figures = {}
    monkeypatch.setattr(report_plot, "_save", lambda fig, path: figures.update({path.name: fig}))
    report_plot.plot_report(tmp_path, episodes, [latest, earlier], learning)
    held, _, _, limits = figures["report.png"].axes
    lines = {line.get_label(): line for line in held.lines}
    assert list(lines["2 ms"].get_ydata()) == [0.5, 0.5]
    assert list(lines["Both on the same start"].get_ydata()) == [0, 0]
    assert limits.patches[0].get_height() == 0.25
    value = figures["learning.png"].axes[4].lines[0]
    np.testing.assert_equal(value.get_ydata(), [-0.1, np.nan])


def test_legacy_screen_without_ppo_or_completed_decisions(tmp_path):
    failed = dict(_checkpoint(2048), passed_2ms=0, passed_1ms=0, mean_hold_s=0.002, worst_hold_s=0.002)
    episode = dict(task="hold", phase="policy", total_decisions=2048, decisions=0, first_failure="physics_warning")
    report_plot.plot_report(tmp_path, [episode], [failed], [])
    assert (tmp_path / "report.png").read_bytes().startswith(b"\x89PNG")
    assert not (tmp_path / "learning.png").exists()
