"""Tests for environments.shared.reporting.csv_output."""

import csv

import pytest

from environments.shared.reporting import CSV_METRIC_COLUMNS, save_evaluation_episodes, write_results_csv
from environments.shared.reporting.csv_output import _compute_fieldnames
from environments.shared.result_bundle import sha256_file


class TestCsvMetricColumns:
    """Tests for CSV_METRIC_COLUMNS schema."""

    def test_contains_distance_traveled(self):
        assert "mean_distance_traveled" in CSV_METRIC_COLUMNS

    def test_contains_forward_vel(self):
        assert "mean_forward_vel" in CSV_METRIC_COLUMNS


class TestComputeFieldnames:
    """Tests for _compute_fieldnames column ordering."""

    def test_fixed_columns_come_first(self):
        rows = [{"trial_id": "1", "stage": 1, "best_mean_reward": 10.0}]
        cols = _compute_fieldnames(rows, fixed_columns=["trial_id", "stage"])
        assert cols[0] == "trial_id"
        assert cols[1] == "stage"

    def test_hparams_sorted_between_fixed_and_metrics(self):
        rows = [{"trial_id": "1", "stage": 1, "ppo_lr": 0.001, "env_bonus": 1.0}]
        cols = _compute_fieldnames(rows, fixed_columns=["trial_id", "stage"])
        hparam_start = 2  # after fixed cols
        metric_start = cols.index("best_mean_reward")
        assert cols[hparam_start:metric_start] == ["env_bonus", "ppo_lr"]

    def test_eval_columns_come_last(self):
        rows = [{"trial_id": "1", "stage": 1, "eval_spin": 0.1, "eval_heading": 0.5}]
        cols = _compute_fieldnames(rows, fixed_columns=["trial_id", "stage"])
        assert cols[-2:] == ["eval_heading", "eval_spin"]

    def test_no_fixed_columns(self):
        rows = [{"best_mean_reward": 10.0, "ppo_lr": 0.001}]
        cols = _compute_fieldnames(rows)
        assert cols[0] == "ppo_lr"  # hparam sorted first
        assert "best_mean_reward" in cols


class TestWriteResultsCsv:
    """Tests for the unified write_results_csv writer."""

    def test_batch_write_creates_file(self, tmp_path):
        rows = [{"trial_id": "t1", "stage": 1, "best_mean_reward": 50.0}]
        path = write_results_csv(rows, tmp_path / "out.csv", fixed_columns=["trial_id", "stage"])
        assert path.exists()
        with open(path, newline="") as f:
            reader = csv.DictReader(f)
            result = list(reader)
        assert len(result) == 1
        assert result[0]["trial_id"] == "t1"
        assert result[0]["best_mean_reward"] == "50.0"

    def test_column_ordering(self, tmp_path):
        rows = [
            {
                "trial_id": "t1",
                "stage": 1,
                "ppo_lr": 0.001,
                "env_bonus": 1.0,
                "best_mean_reward": 50.0,
                "stage_passed": True,
                "eval_spin": 0.1,
            }
        ]
        path = write_results_csv(rows, tmp_path / "out.csv", fixed_columns=["trial_id", "stage"])
        with open(path, newline="") as f:
            reader = csv.DictReader(f)
            fieldnames = reader.fieldnames
        # Fixed columns first
        assert fieldnames[0] == "trial_id"
        assert fieldnames[1] == "stage"
        # Hparams sorted next
        hparam_end = fieldnames.index("best_mean_reward")
        assert sorted(fieldnames[2:hparam_end]) == fieldnames[2:hparam_end]
        # Metric columns in canonical order
        metric_section = fieldnames[hparam_end : hparam_end + len(CSV_METRIC_COLUMNS)]
        assert metric_section == CSV_METRIC_COLUMNS
        assert "stage_passed" in fieldnames and not {"gate_reason", "gate_evaluable"} & set(fieldnames)
        # eval_* at the end
        assert fieldnames[-1] == "eval_spin"

    def test_empty_rows_returns_path_without_creating(self, tmp_path):
        path = write_results_csv([], tmp_path / "out.csv")
        assert not (tmp_path / "out.csv").exists()
        assert path == tmp_path / "out.csv"

    def test_append_creates_new_file(self, tmp_path):
        rows = [{"stage": 1, "best_mean_reward": 10.0}]
        path = write_results_csv(rows, tmp_path / "out.csv", append=True)
        assert path.exists()
        with open(path, newline="") as f:
            result = list(csv.DictReader(f))
        assert len(result) == 1

    def test_append_adds_rows(self, tmp_path):
        csv_path = tmp_path / "out.csv"
        write_results_csv([{"stage": 1, "best_mean_reward": 10.0}], csv_path, append=True)
        write_results_csv([{"stage": 2, "best_mean_reward": 20.0}], csv_path, append=True)
        with open(csv_path, newline="") as f:
            result = list(csv.DictReader(f))
        assert len(result) == 2
        assert result[0]["stage"] == "1"
        assert result[1]["stage"] == "2"

    def test_append_expands_header(self, tmp_path):
        csv_path = tmp_path / "out.csv"
        csv_path.write_text("stage,best_mean_reward,gate_evaluable,gate_reason\n1,10.0,True,failed\n")
        write_results_csv(
            [{"stage": 2, "best_mean_reward": 20.0, "ppo_lr": 0.001}],
            csv_path,
            append=True,
        )
        with open(csv_path, newline="") as f:
            reader = csv.DictReader(f)
            assert "ppo_lr" in reader.fieldnames
            result = list(reader)
        assert len(result) == 2
        # First row should have empty value for the new column
        assert result[0]["ppo_lr"] == ""
        assert result[1]["ppo_lr"] == "0.001"
        assert (result[0]["gate_evaluable"], result[0]["gate_reason"]) == ("True", "failed")
        assert result[1]["gate_evaluable"] == result[1]["gate_reason"] == ""

    @pytest.mark.parametrize("append", [False, True])
    def test_gs_uri_is_refused(self, append, tmp_path, monkeypatch):
        """GCS upload was retired (D-D17): a gs:// URI is an error in both modes, never a local ``gs:`` dir."""
        monkeypatch.chdir(tmp_path)
        with pytest.raises(ValueError, match="writes local files only"):
            write_results_csv([{"stage": 1}], "gs://bucket/file.csv", append=append)
        assert list(tmp_path.iterdir()) == []

    def test_creates_parent_directories(self, tmp_path):
        rows = [{"stage": 1, "best_mean_reward": 10.0}]
        path = write_results_csv(rows, tmp_path / "a" / "b" / "out.csv")
        assert path.exists()

    def test_multiple_rows(self, tmp_path):
        rows = [
            {"trial_id": "t1", "stage": 1, "best_mean_reward": 50.0},
            {"trial_id": "t2", "stage": 1, "best_mean_reward": 60.0},
            {"trial_id": "t3", "stage": 2, "best_mean_reward": 70.0},
        ]
        path = write_results_csv(rows, tmp_path / "out.csv", fixed_columns=["trial_id", "stage"])
        with open(path, newline="") as f:
            result = list(csv.DictReader(f))
        assert len(result) == 3

    def test_extrasaction_ignore(self, tmp_path):
        """Extra keys not in fieldnames should be silently ignored."""
        rows = [{"stage": 1, "best_mean_reward": 10.0, "_internal_flag": True}]
        # _internal_flag is not a known column type, so it becomes a hparam
        path = write_results_csv(rows, tmp_path / "out.csv")
        assert path.exists()

    def test_append_to_file_without_trailing_newline_keeps_rows_separate(self, tmp_path):
        csv_path = tmp_path / "out.csv"
        csv_path.write_text("stage,best_mean_reward\n1,10.0", encoding="utf-8")

        write_results_csv([{"stage": 2, "best_mean_reward": 20.0}], csv_path, append=True)

        with open(csv_path, newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        assert len(rows) == 2
        assert rows[0]["stage"] == "1" and rows[0]["best_mean_reward"] == "10.0"
        assert rows[1]["stage"] == "2" and rows[1]["best_mean_reward"] == "20.0"

    def test_append_ignores_ragged_extra_columns_in_existing_csv(self, tmp_path):
        csv_path = tmp_path / "out.csv"
        csv_path.write_text("stage,best_mean_reward\n1,10.0,stray_extra_cell\n", encoding="utf-8")

        write_results_csv([{"stage": 2, "best_mean_reward": 20.0, "ppo_lr": 0.001}], csv_path, append=True)

        with open(csv_path, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            assert None not in (reader.fieldnames or [])
            rows = list(reader)
        assert len(rows) == 2
        assert rows[0]["stage"] == "1" and rows[1]["ppo_lr"] == "0.001"


class TestSaveEvaluationEpisodesBindings:
    """The evidence names the checkpoint AND the VecNormalize sidecar it ran under."""

    @staticmethod
    def _save(stage_dir, **bindings):
        return save_evaluation_episodes(
            stage_dir,
            rewards=[1.0, 2.0],
            lengths=[10, 12],
            forward_velocities=[0.1, 0.2],
            distances=[1.0, 2.0],
            successes=[True, False],
            evaluation_seed=7,
            checkpoint_label="selected",
            task_sha256=bindings.pop("task_sha256", "sha256:" + "a" * 64),
            **bindings,
        )

    @staticmethod
    def _rows(path):
        with open(path, newline="", encoding="utf-8") as source:
            reader = csv.DictReader(source)
            return list(reader.fieldnames or []), list(reader)

    @pytest.mark.parametrize("task", [None, "", "not-a-digest"])
    def test_refuses_an_invalid_task_before_writing(self, tmp_path, task):
        with pytest.raises(ValueError, match="task_sha256"):
            self._save(tmp_path, task_sha256=task)
        assert not (tmp_path / "evaluation_selected.csv").exists()

    def test_records_both_digests_when_both_artifacts_are_given(self, tmp_path):
        checkpoint = tmp_path / "best_model.zip"
        checkpoint.write_bytes(b"policy")
        sidecar = tmp_path / "best_model_vecnorm.pkl"
        sidecar.write_bytes(b"statistics")

        fieldnames, rows = self._rows(self._save(tmp_path, checkpoint_path=checkpoint, normalization_path=sidecar))

        assert fieldnames[-2:] == ["checkpoint_sha256", "normalization_sha256"]
        assert {row["checkpoint_sha256"] for row in rows} == {sha256_file(checkpoint)}
        assert {row["normalization_sha256"] for row in rows} == {sha256_file(sidecar)}

    def test_omits_the_normalization_column_without_a_sidecar(self, tmp_path):
        """Evidence rolled without a sidecar must not grow an empty column."""
        checkpoint = tmp_path / "best_model.pkl"
        checkpoint.write_bytes(b"params")

        fieldnames, _ = self._rows(self._save(tmp_path, checkpoint_path=checkpoint))

        assert "checkpoint_sha256" in fieldnames
        assert "normalization_sha256" not in fieldnames

    def test_a_missing_sidecar_fails_closed(self, tmp_path):
        checkpoint = tmp_path / "best_model.zip"
        checkpoint.write_bytes(b"policy")

        with pytest.raises(ValueError, match="evaluated VecNormalize statistics does not exist"):
            self._save(tmp_path, checkpoint_path=checkpoint, normalization_path=tmp_path / "missing.pkl")
        assert not (tmp_path / "evaluation_selected.csv").exists()
