"""The Hold audit applies the active six-heading criteria without advancing training."""

import json

from environments.allosaurus_fragilis.scripts import audit_hold
from environments.shared.curriculum.stance_heading_gate import HEADING_GRID_DEG, STANCE_HEADING_GATE_KIND
from environments.shared.reporting.stance_report import SpawnYaw


def test_short_hold_audit_scores_disjoint_seed_groups_and_records_early_falls(monkeypatch):
    turns = []
    apply_turn = audit_hold._apply_spawn_yaw

    def record_turn(env, turn):
        turns.append(turn)
        return apply_turn(env, turn)

    monkeypatch.setattr(audit_hold, "_apply_spawn_yaw", record_turn)
    # Maximum motor commands produce short episodes with no post-settle readings.
    report = audit_hold.run("poor", 3042, panels=2, seeds_per_panel=1)
    json.dumps(report, allow_nan=False)
    assert report["diagnostic_only"] and report["gate_kind"] == STANCE_HEADING_GATE_KIND
    assert report["thresholds"]["min_eval_episodes"] == 40
    assert turns == [SpawnYaw(yaw, whole_scene=True) for yaw in HEADING_GRID_DEG] * 2
    for seed, panel in zip([3042, 3043], report["noisy_panels"], strict=True):
        assert panel["seeds"] == [seed] and panel["n_clean_seeds"] == 0
        assert not panel["passed"] and "would_advance" not in panel
        assert any("n_seeds 1 < min_eval_episodes 40" in reason for reason in panel["failures"])
        for yaw, row in zip(HEADING_GRID_DEG, panel["episodes"], strict=True):
            assert (row["seed"], row["yaw_deg"]) == (seed, yaw)
            assert row["floor"]["terminated"] and row["steady"] is None
            assert row["floor"]["min_foot_load_share"] is None
            assert any(reason.startswith("horizon:") for reason in row["reasons"])


def test_a_full_length_hold_can_pass_the_touch_check_while_unloading_a_leg():
    from environments.shared.config import build_env, load_stage_config
    from environments.shared.curriculum.stance_gate_v2 import StanceV2Thresholds, classify_stance_episode, reason_key

    stage = load_stage_config(audit_hold.MODEL, "hold")
    thresholds = StanceV2Thresholds.from_curriculum(stage["curriculum_kwargs"])
    assert not thresholds.declares_statue_criteria()  # a D-D74 biped: no statue panel (no statue ratio)
    # Physics r3's 3,000-point hold ceiling: balance returns 2973.3 and uneven 2685.1 here (2026-12-14).
    floors = {"balance": 2900.0, "uneven": 2600.0}
    with build_env(audit_hold.MODEL, "hold") as env:
        for control, floor in floors.items():
            row, metrics = audit_hold._record_episode(env, control, 3042, thresholds.settle_steps, -90.0)
            assert row["length"] == 1000 and row["return"] > floor
            assert row["steady"]["v1_unsupported"] == 0.0 and metrics.all_feet_support == 1.0
            failures = classify_stance_episode(metrics, thresholds, horizon=1000)
            if control == "balance":
                assert not failures
            else:
                assert metrics.min_foot_load_share < 0.30
                assert {reason_key(reason) for reason in failures} >= {
                    "min_foot_load_share",
                    "min_foot_load_share_windowed",
                    "min_support_geom_coverage",
                    "min_support_geom_duty",
                }
