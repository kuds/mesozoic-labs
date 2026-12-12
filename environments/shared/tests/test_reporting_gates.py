"""Tests for environments.shared.reporting.gates."""

import pytest

from environments.shared.curriculum.gate_schema import GATE_KINDS
from environments.shared.reporting import evaluate_recorded_gate, evaluate_stage_gate


class TestStrictRecordedGate:
    def test_requires_every_enabled_metric_and_consecutive_windows(self):
        curriculum = {
            "min_avg_reward": 100.0,
            "min_avg_forward_vel": 2.0,
            "min_eval_episodes": 10,
            "required_consecutive": 2,
        }
        incomplete = [
            {"mean_reward": 120.0, "n_episodes": 10},
            {"mean_reward": 130.0, "n_episodes": 10},
        ]
        assert evaluate_recorded_gate(curriculum, incomplete) is None

        complete = [
            {"mean_reward": 120.0, "mean_forward_vel": 2.1, "n_episodes": 10},
            {"mean_reward": 130.0, "mean_forward_vel": 2.2, "n_episodes": 10},
        ]
        assert evaluate_recorded_gate(curriculum, complete) is True

    def test_returns_false_when_complete_history_never_passes(self):
        curriculum = {"min_avg_reward": 100.0, "required_consecutive": 2}
        evaluations = [
            {"mean_reward": 120.0, "n_episodes": 10},
            {"mean_reward": 90.0, "n_episodes": 10},
        ]
        assert evaluate_recorded_gate(curriculum, evaluations) is False


class TestStanceQualityRecordedGate:
    """The hold criteria are CEILINGS, so the direction has to be right.

    Reporting them as floors, or omitting them, would describe a hold-gated
    stage as gated on its reward rail alone -- a threshold the statue clears
    by 68%, which is the claim the gate exists to refute.
    """

    CURRICULUM = {
        "min_avg_reward": 1950.0,
        "min_full_horizon_fraction": 0.95,
        "max_unsupported_duty": 0.02,
        "max_unsupported_duty_ucb": 0.02,
        "min_eval_episodes": 40,
        "required_consecutive": 2,
    }

    def _eval(self, duty, ucb=None, horizon=1.0, reward=3271.8):
        return {
            "mean_reward": reward,
            "full_horizon_fraction": horizon,
            "mean_unsupported_duty": duty,
            "unsupported_duty_ucb": duty if ucb is None else ucb,
            "n_episodes": 40,
        }

    def test_statue_panel_passes(self):
        assert evaluate_recorded_gate(self.CURRICULUM, [self._eval(0.0)] * 2) is True

    def test_chatterer_panel_fails_despite_clearing_the_reward_rail(self):
        # Measured: duty 0.319, reward 2133.4 -- above the 1950 rail.
        history = [self._eval(0.319, ucb=0.322, reward=2133.4)] * 2
        assert evaluate_recorded_gate(self.CURRICULUM, history) is False

    def test_duty_is_a_ceiling_not_a_floor(self):
        """A duty far ABOVE the threshold must fail, not pass."""
        assert evaluate_recorded_gate(self.CURRICULUM, [self._eval(0.9)] * 2) is False

    def test_bound_binds_when_the_raw_mean_would_pass(self):
        history = [self._eval(0.018, ucb=0.021)] * 2
        assert evaluate_recorded_gate(self.CURRICULUM, history) is False

    def test_missing_stance_metrics_cannot_prove_a_pass(self):
        """An old history lacking the hold keys is unprovable, not a pass."""
        legacy = [{"mean_reward": 3271.8, "n_episodes": 40}] * 2
        assert evaluate_recorded_gate(self.CURRICULUM, legacy) is None

    def test_v1_requires_enough_duty_measurements_in_each_consecutive_panel(self):
        curriculum = dict(self.CURRICULUM, gate_kind="hold_quality/v1", required_consecutive=3)
        complete = dict(self._eval(0.02, horizon=0.95), n_duty_episodes=38)
        assert evaluate_recorded_gate(curriculum, [complete] * 3) is True
        assert evaluate_recorded_gate(curriculum, [complete, self._eval(0.0), complete]) is None
        for n in (5, 37, 38.5, 41, float("nan")):
            short = dict(complete, n_duty_episodes=n)
            assert evaluate_recorded_gate(curriculum, [complete, short, complete, complete]) is False
            assert evaluate_recorded_gate(curriculum, [short, complete, complete, complete]) is True


class TestEvaluateStageGate:
    """The advancement decision, which used to live in each trainer.

    Run 20260802_203215 is the regression these cover: a hold-gated stage 1
    whose reward cleared its rail advanced to stage 2 with
    ``publication_gate_passed = True`` recorded beside a hold report reading
    ``GATE: FAIL`` at 10.6x the duty ceiling, because the notebook's private
    checklist knew only about reward and length.
    """

    # As shipped in configs/tyrannosaurus_rex/anatomical/hold.toml: note there is no
    # min_avg_episode_length, so a reward-only reading of this block has
    # exactly one criterion, which the statue clears by 68%.
    STANCE_CURRICULUM = {
        "gate_kind": "hold_quality/v1",
        "gate_schema_version": 1,
        "min_full_horizon_fraction": 0.95,
        "max_unsupported_duty": 0.02,
        "max_unsupported_duty_ucb": 0.02,
        "settle_steps": 200,
        "min_eval_episodes": 40,
        "min_avg_reward": 1950.0,
        "required_consecutive": 3,
    }

    # The measured stage-1 result: clears the 1950 rail at 2295.5.
    STANCE_RESULTS = {
        "best_model_reward": 2297.0,
        "best_model_length": 1000.0,
        "mean_reward": 2314.7,
        "mean_episode_length": 1000.0,
    }

    def _report(self, passed, failures=(), gate_kind="hold_quality/v1"):
        return {"gate_kind": gate_kind, "passed": passed, "failures": list(failures)}

    def test_stance_stage_without_a_panel_cannot_pass_on_its_reward_rail(self):
        """The exact 20260802_203215 defect: reward clears, nothing measured the hold."""
        passed, failures = evaluate_stage_gate(
            self.STANCE_CURRICULUM,
            self.STANCE_RESULTS,
            stage=1,
        )
        assert passed is False
        assert any("no hold panel was measured" in failure for failure in failures)

    def test_stance_stage_fails_with_the_panel_s_own_reasons(self):
        report = self._report(
            False,
            ["mean_unsupported_duty 0.2120 > 0.0200", "unsupported_duty_ucb 0.2153 > 0.0200"],
        )
        passed, failures = evaluate_stage_gate(
            self.STANCE_CURRICULUM,
            self.STANCE_RESULTS,
            stage=1,
            stance_report=report,
        )
        assert passed is False
        assert failures == report["failures"]

    def test_stance_stage_passes_when_the_panel_passes(self):
        passed, failures = evaluate_stage_gate(
            self.STANCE_CURRICULUM,
            self.STANCE_RESULTS,
            stage=1,
            stance_report=self._report(True),
        )
        assert passed is True
        assert failures == []

    @pytest.mark.parametrize("marker", ["spawn_yaw", "hold_constant", "filter_actions_hz", "impulse"])
    def test_a_v1_probe_cannot_supply_the_verdict(self, marker):
        report = {**self._report(True), marker: 0.0}
        passed, failures = evaluate_stage_gate(
            self.STANCE_CURRICULUM, self.STANCE_RESULTS, stage=1, stance_report=report
        )
        assert not passed and "probe" in failures[0]
        report[marker] = None
        assert evaluate_stage_gate(self.STANCE_CURRICULUM, {}, stage=1, stance_report=report) == (True, [])

    def test_stance_stage_rejects_a_verdict_for_a_different_gate(self):
        passed, failures = evaluate_stage_gate(
            self.STANCE_CURRICULUM,
            self.STANCE_RESULTS,
            stage=1,
            stance_report=self._report(True, gate_kind="reward_and_length/v1"),
        )
        assert passed is False
        assert any("different gate" in failure for failure in failures)

    def test_v1_rejects_a_report_scored_under_a_different_kind(self):
        report = dict(self._report(True), scored_gate_kind="hold_quality/v2")
        assert not evaluate_stage_gate(self.STANCE_CURRICULUM, {}, stage=1, stance_report=report)[0]

    def test_a_report_scored_under_a_renamed_kind_names_the_new_one(self, tmp_path):
        # Decision D-D82 (5) and (6): a hold report scored before its kind was renamed carries the old name and is
        # refused naming the rename, not as a verdict for a different gate.  The real D-D82 entries, one hop each.
        from .stance_heading_helpers import HEADING_CURRICULUM, heading_report

        def renamed(old, new):
            return (
                f"{old!r}: gate_kind {old!r} was renamed to {new!r} (decision D-D82); use {new!r} (no reader accepts "
                "both names, so a frozen record declaring the old one cannot be re-judged: retrain the stage)"
            )

        passed, failures = evaluate_stage_gate(
            self.STANCE_CURRICULUM,
            self.STANCE_RESULTS,
            stage=1,
            stance_report=self._report(True, gate_kind="stance_quality/v1"),
        )
        assert (passed, failures) == (
            False,
            [
                "stage 1 declares hold_quality/v1 but the hold report scored "
                + renamed("stance_quality/v1", "hold_quality/v1")
            ],
        )
        report = heading_report(tmp_path)
        assert evaluate_stage_gate(
            HEADING_CURRICULUM, {"best_model_reward": 1e9}, stage=1, stance_report=report, stage_dir=tmp_path
        ) == (True, [])
        passed, failures = evaluate_stage_gate(
            HEADING_CURRICULUM,
            {"best_model_reward": 1e9},
            stage=1,
            stance_report={**report, "scored_gate_kind": "stance_quality_heading/v1"},
            stage_dir=tmp_path,
        )
        assert passed is False
        assert (
            "stage 1 declares hold_quality_heading/v1 but the hold report was scored by "
            + renamed("stance_quality_heading/v1", "hold_quality_heading/v1")
        ) in failures
        # A report scored by an unrelated kind keeps today's text.
        _, failures = evaluate_stage_gate(
            self.STANCE_CURRICULUM,
            self.STANCE_RESULTS,
            stage=1,
            stance_report=self._report(True, gate_kind="hold_quality_heading/v1"),
        )
        assert failures == [
            "stage 1 declares hold_quality/v1 but the hold report scored 'hold_quality_heading/v1'; a verdict "
            "for a different gate cannot certify this one"
        ]

    @pytest.mark.parametrize("verdict", [None, "true", 1])
    def test_stance_stage_rejects_a_non_boolean_verdict(self, verdict):
        passed, _ = evaluate_stage_gate(
            self.STANCE_CURRICULUM,
            self.STANCE_RESULTS,
            stage=1,
            stance_report=self._report(verdict),
        )
        assert passed is False

    def test_stance_stage_that_failed_without_naming_a_reason_still_fails(self):
        passed, failures = evaluate_stage_gate(
            self.STANCE_CURRICULUM,
            self.STANCE_RESULTS,
            stage=1,
            stance_report=self._report(False, []),
        )
        assert passed is False
        assert failures  # never silently empty, or the raised message says nothing


class TestEvaluateStageGateRewardAndLength:
    """Stage 2/3 semantics, preserved exactly from the notebook checklist."""

    CURRICULUM = {
        "gate_kind": "reward_and_length/v1",
        "gate_schema_version": 1,
        "min_avg_reward": 100.0,
        "min_avg_episode_length": 750.0,
        "min_avg_forward_vel": 2.0,
        "required_consecutive": 3,
    }

    def test_passes_when_every_declared_criterion_holds(self):
        passed, failures = evaluate_stage_gate(
            self.CURRICULUM,
            {"best_model_reward": 150.0, "best_model_length": 800.0, "best_model_fwd_vel": 2.5},
            stage=2,
        )
        assert (passed, failures) == (True, [])

    def test_names_every_criterion_that_failed(self):
        passed, failures = evaluate_stage_gate(
            self.CURRICULUM,
            {"best_model_reward": 50.0, "best_model_length": 700.0, "best_model_fwd_vel": 1.0},
            stage=2,
        )
        assert passed is False
        assert len(failures) == 3

    def test_undeclared_criteria_do_not_apply(self):
        """stage3 declares no length or velocity floor; absence must not gate."""
        curriculum = {"gate_kind": "reward_and_length/v1", "gate_schema_version": 1, "min_avg_reward": 100.0}
        passed, _ = evaluate_stage_gate(curriculum, {"best_model_reward": 150.0}, stage=3)
        assert passed is True

    def test_falls_back_through_best_eval_to_the_live_mean(self):
        """The trainers write "" for a metric they could not measure."""
        passed, _ = evaluate_stage_gate(
            {"gate_kind": "reward_and_length/v1", "gate_schema_version": 1, "min_avg_reward": 100.0},
            {"best_model_reward": "", "best_eval_reward": "", "mean_reward": 150.0},
            stage=2,
        )
        assert passed is True

    def test_an_unmeasurable_criterion_fails_rather_than_passing(self):
        passed, failures = evaluate_stage_gate(
            {"gate_kind": "reward_and_length/v1", "gate_schema_version": 1, "min_avg_reward": 100.0},
            {"best_model_reward": "", "best_eval_reward": "", "mean_reward": ""},
            stage=2,
        )
        assert passed is False
        assert any("no reward measurement" in failure for failure in failures)


class TestRetiredTaskSuccessGate:
    """task_success/v1 and min_success_rate were deleted with the hunt nodes (decision D-D59).

    A frozen record that still names either is refused naming the decision,
    never judged on the reward rail and floors it has left; the recorded
    history of such a stage proves nothing.
    """

    TASK_SUCCESS = {
        "gate_kind": "task_success/v1",
        "gate_schema_version": 1,
        "min_success_lcb": 0.5,
        "min_eval_episodes": 30,
        "min_avg_reward": 361.0,
        "required_consecutive": 1,
    }
    SUCCESS_FLOOR = {
        "gate_kind": "reward_and_length/v1",
        "gate_schema_version": 1,
        "min_avg_reward": 100.0,
        "min_success_rate": 0.5,
        "required_consecutive": 1,
    }

    def test_a_task_success_history_with_its_counts_proves_nothing(self):
        history = [
            {
                "mean_reward": 600.0,
                "mean_episode_length": 1000.0,
                "n_episodes": 30,
                "mean_success_rate": 1.0,
                "success_count": 30,
                "n_success_samples": 30,
            }
        ] * 3
        assert evaluate_recorded_gate(self.TASK_SUCCESS, history) is None

    def test_a_success_floor_history_proves_nothing_even_when_every_metric_clears(self):
        history = [{"mean_reward": 600.0, "n_episodes": 30, "mean_success_rate": 1.0}] * 3
        assert evaluate_recorded_gate(self.SUCCESS_FLOOR, history) is None
        # Without the retired key the same history is judged as before.
        floor_free = {key: value for key, value in self.SUCCESS_FLOOR.items() if key != "min_success_rate"}
        assert evaluate_recorded_gate(floor_free, history) is True

    def test_the_judge_names_every_retired_name(self):
        passed, failures = evaluate_stage_gate(
            self.TASK_SUCCESS, {"best_model_reward": 1e9, "best_model_length": 1000.0}, stage=3
        )
        assert passed is False
        assert failures == [
            "stage 3: gate_kind 'task_success/v1' was removed with the hunt nodes (decision D-D59); no gate reader "
            "evaluates it, so a stage or record declaring it is refused (a stage declares a registered kind "
            f"instead, e.g. 'command_tracking/v1' for a locomote stage; known kinds: {sorted(GATE_KINDS)}; a frozen "
            "record cannot be re-judged, so retrain the stage)",
            "stage 3: [curriculum] key 'min_success_lcb' was removed with the hunt nodes (decision D-D59); no gate "
            "reader evaluates it, so a stage or record setting it is refused (delete the key)",
        ]

    def test_a_success_floor_is_refused_even_when_every_metric_clears(self):
        passed, failures = evaluate_stage_gate(
            self.SUCCESS_FLOOR, {"best_model_reward": 1e9, "best_model_success_rate": 1.0}, stage=3
        )
        assert passed is False
        assert len(failures) == 1 and "'min_success_rate' was removed" in failures[0] and "D-D59" in failures[0]

    def test_reward_and_length_is_still_routed(self):
        """The tightened fallthrough keeps the historical kind on its arm."""
        curriculum = {"gate_kind": "reward_and_length/v1", "gate_schema_version": 1, "min_avg_reward": 100.0}
        assert evaluate_stage_gate(curriculum, {"best_model_reward": 150.0}, stage=2) == (True, [])


class TestEvaluateStageGateFailsClosed:
    def test_an_undeclared_gate_kind_cannot_pass(self):
        passed, failures = evaluate_stage_gate({"min_avg_reward": 100.0}, {"best_model_reward": 9999.0}, stage=1)
        assert passed is False
        assert any("no gate_kind" in failure for failure in failures)

    def test_an_unknown_gate_kind_cannot_pass(self):
        # stance_quality/v2 (hold_quality/v2 since D-D82) was the stand-in unknown kind here until D-D23
        # registered it; the next unregistered hold revision takes its place.
        passed, failures = evaluate_stage_gate(
            {"gate_kind": "hold_quality/v9", "gate_schema_version": 1},
            {"best_model_reward": 9999.0},
            stage=1,
        )
        assert passed is False
        assert any("unknown gate_kind" in failure for failure in failures)

    def test_stance_quality_v2_without_a_report_cannot_pass_on_reward(self):
        """The registered v2 kind with no report is refused by its own arm, never the reward conjunction."""
        passed, failures = evaluate_stage_gate(
            {"gate_kind": "hold_quality/v2", "gate_schema_version": 1, "min_avg_reward": 100.0},
            {"best_model_reward": 9999.0},
            stage=1,
        )
        assert passed is False
        assert any("no hold gate report was produced" in failure for failure in failures)

    def test_none_v1_refuses_to_advance(self):
        passed, failures = evaluate_stage_gate(
            {"gate_kind": "none/v1", "gate_schema_version": 1},
            {"best_model_reward": 9999.0},
            stage=1,
        )
        assert passed is False
        assert failures


class TestEvaluateStageGateAdversarial:
    """Probes that returned a spurious PASS against the first implementation.

    Each was measured, not imagined: the assertions below are the observed
    wrong answers, inverted.
    """

    def test_a_nan_metric_does_not_clear_a_floor(self):
        """``nan < threshold`` is False, so an unfiltered NaN passed everything."""
        passed, failures = evaluate_stage_gate(
            {"gate_kind": "reward_and_length/v1", "gate_schema_version": 1, "min_avg_reward": 100.0},
            {"best_model_reward": float("nan")},
            stage=2,
        )
        assert passed is False
        assert any("no reward measurement" in failure for failure in failures)

    def test_an_infinite_metric_does_not_clear_a_floor(self):
        passed, _ = evaluate_stage_gate(
            {"gate_kind": "reward_and_length/v1", "gate_schema_version": 1, "min_avg_reward": 100.0},
            {"best_model_reward": float("-inf")},
            stage=2,
        )
        assert passed is False

    def test_a_nan_still_falls_through_to_a_finite_fallback(self):
        """Rejecting NaN must not break the best_model -> best_eval -> mean chain."""
        passed, _ = evaluate_stage_gate(
            {"gate_kind": "reward_and_length/v1", "gate_schema_version": 1, "min_avg_reward": 100.0},
            {"best_model_reward": float("nan"), "best_eval_reward": 150.0},
            stage=2,
        )
        assert passed is True

    def test_a_declared_gate_with_no_threshold_checks_nothing_and_fails(self):
        """An empty conjunction is vacuously true, so it passed any policy."""
        passed, failures = evaluate_stage_gate(
            {"gate_kind": "reward_and_length/v1", "gate_schema_version": 1},
            {"best_model_reward": -9999.0},
            stage=2,
        )
        assert passed is False
        assert any("checks nothing" in failure for failure in failures)

    def test_a_string_failure_list_is_not_shredded_into_characters(self):
        """A bare string is iterable; comprehending it produced 13 one-char reasons."""
        _, failures = evaluate_stage_gate(
            {"gate_kind": "hold_quality/v1", "gate_schema_version": 1},
            {},
            stage=1,
            stance_report={"gate_kind": "hold_quality/v1", "passed": False, "failures": "duty too high"},
        )
        assert failures == ["duty too high"]


class TestFiniteGateMetricCannotRaise:
    """A gate helper that raises takes a finished stage's artifacts with it.

    `value == ""` is an ELEMENTWISE comparison against a numpy array, so the
    following `if` raised "truth value of an array ... is ambiguous". Reachable
    from any caller that hands through an array-valued metric.
    """

    @pytest.mark.parametrize(
        ("value", "expected"),
        [
            (None, None),
            ("", None),
            ("   ", None),
            ("abc", None),
            ("3.5", 3.5),
            (1.5, 1.5),
            (float("nan"), None),
            (float("inf"), None),
            (float("-inf"), None),
        ],
    )
    def test_scalar_sentinels(self, value, expected):
        from environments.shared.curriculum.gate_schema import finite_gate_metric

        assert finite_gate_metric(value) == expected or finite_gate_metric(value) is expected

    def test_numpy_inputs_never_raise(self):
        import numpy as np

        from environments.shared.curriculum.gate_schema import finite_gate_metric

        assert finite_gate_metric(np.float64(2.5)) == 2.5
        assert finite_gate_metric(np.float64("nan")) is None
        assert finite_gate_metric(np.array(2.0)) == 2.0
        # The case that used to raise. Unmeasurable is the right answer; what
        # matters is that it is an answer rather than an exception.
        assert finite_gate_metric(np.array([1.0, 2.0])) is None
        assert finite_gate_metric(np.array([])) is None


class TestUnmeasuredPanelMetricsFailByName:
    """Review ER4: an absent or null panel metric is unmeasured, never zero.

    ``build_stage_results_from_eval_data`` now leaves the velocity/success
    keys out when no post-training panel ran; the gate must name the missing
    measurement rather than compare a fabricated 0.0 against the floor.
    """

    CURRICULUM = {
        "gate_kind": "reward_and_length/v1",
        "gate_schema_version": 1,
        "min_avg_reward": -1.0,
        "min_avg_forward_vel": 1.0,
    }

    @pytest.mark.parametrize(
        "results",
        [
            {"mean_reward": 10.0},
            {"mean_reward": 10.0, "mean_forward_vel": None},
        ],
        ids=["absent", "null"],
    )
    def test_names_each_unmeasured_criterion(self, results):
        passed, failures = evaluate_stage_gate(self.CURRICULUM, results, stage=2)
        assert passed is False
        assert any("no forward-velocity measurement" in failure for failure in failures)
        assert not any("0.00" in failure for failure in failures)

    def test_measured_metrics_still_judge_normally(self):
        results = {"mean_reward": 10.0, "mean_forward_vel": 1.5}
        assert evaluate_stage_gate(self.CURRICULUM, results, stage=2) == (True, [])
