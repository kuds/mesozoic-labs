"""Tests for the training visualization utilities."""

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from environments.shared.model_id import ModelId

matplotlib = pytest.importorskip("matplotlib")


def _panels(fig):
    """Map each axes of *fig* to its panel name, the title after the model/algorithm prefix."""
    return {ax.get_title().split(" – ")[-1]: ax for ax in fig.axes}


def _drawn(ax):
    """True if *ax* shows a bar or a line with a finite point (``has_data`` also counts an all-NaN line)."""
    lines = ax.get_lines()
    return bool(ax.patches) or any(np.isfinite(np.asarray(line.get_ydata(), dtype=float)).any() for line in lines)


class TestPlotTrainingCurves:
    """Tests for plot_training_curves."""

    def test_saves_png_from_evaluations_npz(self, tmp_path):
        matplotlib.use("Agg")

        from environments.shared.visualization import plot_training_curves

        # Create evaluations.npz
        rewards = np.array([[10.0, 12.0], [20.0, 22.0]])
        lengths = np.array([[100, 110], [200, 210]])
        timesteps = np.array([50000, 100000])
        np.savez(
            str(tmp_path / "evaluations.npz"),
            results=rewards,
            ep_lengths=lengths,
            timesteps=timesteps,
        )

        stage_configs = {1: {"name": "Balance", "curriculum_kwargs": {}}}
        save_path = tmp_path / "training_curves.png"

        fig = plot_training_curves(
            [(1, tmp_path)],
            stage_configs,
            model_id=ModelId("velociraptor_mongoliensis", "anatomical"),
            algorithm="ppo",
            save_path=save_path,
        )
        import matplotlib.pyplot as plt

        plt.close(fig)

        assert save_path.exists()
        assert save_path.stat().st_size > 0

    def test_handles_missing_eval_log(self, tmp_path):
        matplotlib.use("Agg")

        from environments.shared.visualization import plot_training_curves

        stage_configs = {1: {"name": "Balance"}}
        save_path = tmp_path / "training_curves.png"

        fig = plot_training_curves(
            [(1, tmp_path)],
            stage_configs,
            model_id=ModelId("velociraptor_mongoliensis", "anatomical"),
            algorithm="ppo",
            save_path=save_path,
        )
        import matplotlib.pyplot as plt

        plt.close(fig)
        # File is still saved (just empty plots)
        assert save_path.exists()


class TestPlotDiagnosticsGraphs:
    """Tests for plot_diagnostics_graphs."""

    def test_saves_locomotion_health_and_behavioral_metrics(self, tmp_path):
        matplotlib.use("Agg")

        from environments.shared.visualization import plot_diagnostics_graphs

        # Create minimal diagnostics.npz
        ts = np.array([50000, 100000])
        np.savez(
            str(tmp_path / "diagnostics.npz"),
            timesteps=ts,
            tilt_angle=np.array([0.1, 0.05]),
            forward_vel=np.array([0.5, 1.0]),
            pelvis_height=np.array([0.8, 0.85]),
            reward_energy=np.array([-0.1, -0.2]),
            reward_forward=np.array([0.5, 1.0]),
        )

        stage_configs = {1: {"name": "Balance"}}

        fig1, fig2 = plot_diagnostics_graphs(
            [(1, tmp_path)],
            stage_configs,
            model_id=ModelId("velociraptor_mongoliensis", "anatomical"),
            algorithm="ppo",
            save_dir=tmp_path,
            show=False,
        )

        assert (tmp_path / "locomotion_health.png").exists()
        assert (tmp_path / "behavioral_metrics.png").exists()

    def test_plots_distance_traveled_and_drift(self, tmp_path):
        matplotlib.use("Agg")

        from environments.shared.visualization import plot_diagnostics_graphs

        ts = np.array([50000, 100000])
        np.savez(
            str(tmp_path / "diagnostics.npz"),
            timesteps=ts,
            tilt_angle=np.array([0.1, 0.05]),
            forward_vel=np.array([0.5, 1.0]),
            pelvis_height=np.array([0.8, 0.85]),
            reward_energy=np.array([-0.1, -0.2]),
            distance_traveled=np.array([0.5, 2.3]),
            drift_distance=np.array([0.1, 0.3]),
        )

        stage_configs = {1: {"name": "Balance"}}

        fig1, fig2 = plot_diagnostics_graphs(
            [(1, tmp_path)],
            stage_configs,
            model_id=ModelId("velociraptor_mongoliensis", "anatomical"),
            algorithm="ppo",
            save_dir=tmp_path,
            show=False,
        )

        assert (tmp_path / "behavioral_metrics.png").exists()
        # Distance traveled across the top row, heading and drift below (3 axes)
        assert fig2.axes[0] is not None
        assert len(fig2.axes) == 3

    def test_adds_no_row_with_prey_data(self, tmp_path):
        """The hunt's third row (prey distance, strike / bite success) left with the hunt (decision D-D59)."""
        matplotlib.use("Agg")

        from environments.shared.visualization import plot_diagnostics_graphs

        ts = np.array([50000, 100000])
        np.savez(
            str(tmp_path / "diagnostics.npz"),
            timesteps=ts,
            tilt_angle=np.array([0.1, 0.05]),
            forward_vel=np.array([0.5, 1.0]),
            pelvis_height=np.array([0.8, 0.85]),
            reward_energy=np.array([-0.1, -0.2]),
            prey_distance=np.array([5.0, 4.5]),
            strike_success=np.array([0.0, 0.1]),
        )

        stage_configs = {2: {"name": "Locomote"}}

        fig1, fig2 = plot_diagnostics_graphs(
            [(2, tmp_path)],
            stage_configs,
            model_id=ModelId("velociraptor_mongoliensis", "anatomical"),
            algorithm="ppo",
            save_dir=tmp_path,
            show=False,
        )

        assert (tmp_path / "behavioral_metrics.png").exists()
        # The hunt's prey-distance and strike-success row left with the hunt (decision D-D59)
        assert len(fig2.axes) == 3

    @pytest.mark.parametrize("stage", ["hold", "locomote"])
    def test_reward_decomposition_includes_implicit_allosaurus_terms(self, tmp_path, stage):
        """Allosaurus has a fixed posture term and uses constructor defaults for several Hold weights."""
        matplotlib.use("Agg")

        from environments.shared.config import load_stage_config
        from environments.shared.visualization import plot_diagnostics_graphs

        model = ModelId("allosaurus_fragilis", "anatomical")
        config = load_stage_config(model, stage)
        np.savez(
            tmp_path / "diagnostics.npz",
            timesteps=[1000, 2000],
            reward_alive=[0.95, 0.98],
            reward_posture=[0.79, 0.88],
            reward_energy=[-0.01, -0.02],
            reward_termination=[0.0, -0.05],
            reward_drift=[-0.10, -0.03],
            reward_neck_home_pose=[np.nan, np.nan],
            reward_tail=[0.0, 0.0],
        )
        health, _ = plot_diagnostics_graphs([(stage, tmp_path)], {stage: config}, model, "ppo", show=False)
        labels = {line.get_label() for line in _panels(health)["Reward Decomposition"].get_lines()}
        assert labels == {f"S{stage} {term}" for term in ("alive", "posture", "energy", "termination", "drift")}

    def test_the_reward_decomposition_shows_a_live_stages_stand_block_terms(self, tmp_path):
        """A term the locomote stage's ``[env]`` leaves at 0 is paid on its stand episodes when the stand block names
        its weight (decision D-D62), so the decomposition draws it; a term neither pays stays hidden."""
        matplotlib.use("Agg")

        from environments.shared.direction_commands import DirectionCommandConfig
        from environments.shared.visualization import plot_diagnostics_graphs

        np.savez(
            str(tmp_path / "diagnostics.npz"),
            timesteps=np.array([50000, 100000]),
            reward_energy=np.array([-0.1, -0.2]),
            reward_tail_home_pose=np.array([0.02, 0.03]),
            reward_neck_home_pose=np.array([0.01, 0.01]),
        )
        command = DirectionCommandConfig(stop_probability=0.15, stand_weights={"tail_home_pose_weight": 0.25})
        env_kwargs = {"energy_penalty_weight": 0.03, "tail_home_pose_weight": 0.0, "neck_home_pose_weight": 0.0}

        def drawn(**extra: Any) -> set[str]:
            stage_configs: dict[int | str, dict[str, Any]] = {
                2: {"name": "Locomote", "env_kwargs": {**env_kwargs, **extra}}
            }
            fig1, _ = plot_diagnostics_graphs(
                [(2, tmp_path)],
                stage_configs,
                model_id=ModelId("velociraptor_mongoliensis", "anatomical"),
                algorithm="ppo",
                save_dir=tmp_path,
                show=False,
            )
            return {line.get_label() for line in _panels(fig1)["Reward Decomposition"].get_lines()}

        live = drawn(command_mode="heading_and_speed", command_config=command)
        assert {"S2 energy", "S2 tail_home_pose"} <= live and "S2 neck_home_pose" not in live
        assert "S2 tail_home_pose" not in drawn(), "without a stand block a zero-weight term stays hidden"

    def test_the_reward_decomposition_draws_a_live_stages_tracking_term(self, tmp_path):
        """The locomote stage's dominant term, ``reward_tracking`` (a ``COMMAND_TRACKING_KEYS`` series of
        diagnostics.npz), is drawn on a live stage whose command config pays it (``tracking_weight`` above 0); a
        command-free stage draws exactly the lines, in exactly the colours, it drew before."""
        matplotlib.use("Agg")

        from environments.shared.direction_commands import DirectionCommandConfig
        from environments.shared.visualization import plot_diagnostics_graphs

        def drawn(directory: Path, **env: Any) -> dict[str, Any]:
            stage_configs: dict[int | str, dict[str, Any]] = {
                2: {"name": "Locomote", "env_kwargs": {"energy_penalty_weight": 0.03, **env}}
            }
            fig1, _ = plot_diagnostics_graphs(
                [(2, directory)],
                stage_configs,
                model_id=ModelId("velociraptor_mongoliensis", "anatomical"),
                algorithm="ppo",
                save_dir=directory,
                show=False,
            )
            return {line.get_label(): line.get_color() for line in _panels(fig1)["Reward Decomposition"].get_lines()}

        series = {"timesteps": np.array([50000, 100000]), "reward_energy": np.array([-0.1, -0.2])}
        free = tmp_path / "free"
        free.mkdir()
        np.savez(str(free / "diagnostics.npz"), **series)
        live = tmp_path / "live"
        live.mkdir()
        np.savez(str(live / "diagnostics.npz"), **series, reward_tracking=np.array([1.2, 1.8]))
        command = DirectionCommandConfig(stop_probability=0.15, tracking_weight=2.5)
        walk = drawn(live, command_mode="heading_and_speed", command_config=command)
        assert set(walk) == {"S2 energy", "S2 tracking"}
        # A recorded command config (stage_config.json's record) counts the same way.
        recorded = drawn(live, command_mode="heading_and_speed", command_config=command.field_record())
        assert recorded == walk
        stance = drawn(free)
        assert stance == {"S2 energy": walk["S2 energy"]}, "a command-free stage draws what it drew, in its colour"
        # A tracking series beside a command-free config is never drawn as a decomposition term.
        assert "S2 tracking" not in drawn(live)

    def test_the_tracking_term_shares_no_colour_with_the_terms_its_tab10_index_wraps_onto(self, tmp_path):
        """``reward_tracking`` sits at a tab10 index that wraps onto ``reward_tail``, ``reward_height`` and
        ``reward_stance_width``; at one stage's line style it would be told from them by the legend order alone.  It
        is drawn in its own colour (no tab10 colour) and a heavier line; the other terms keep theirs."""
        matplotlib.use("Agg")
        from matplotlib.colors import to_rgba

        from environments.shared.direction_commands import DirectionCommandConfig
        from environments.shared.visualization import plot_diagnostics_graphs

        sharing = {
            "reward_tail": "tail_stability_weight",
            "reward_height": "height_weight",
            "reward_stance_width": "stance_width_weight",
        }
        series = {"timesteps": np.array([50000, 100000]), "reward_tracking": np.array([1.2, 1.8])}
        series.update({key: np.array([0.1, 0.2]) for key in sharing})
        np.savez(str(tmp_path / "diagnostics.npz"), **series)
        env = {weight: 0.5 for weight in sharing.values()}
        command = DirectionCommandConfig(stop_probability=0.15, tracking_weight=2.5)
        stage_configs: dict[int | str, dict[str, Any]] = {
            2: {
                "name": "Locomote",
                "env_kwargs": {**env, "command_mode": "heading_and_speed", "command_config": command},
            }
        }
        fig1, _ = plot_diagnostics_graphs(
            [(2, tmp_path)],
            stage_configs,
            model_id=ModelId("velociraptor_mongoliensis", "anatomical"),
            algorithm="ppo",
            save_dir=tmp_path,
            show=False,
        )
        lines = {line.get_label(): line for line in _panels(fig1)["Reward Decomposition"].get_lines()}
        assert set(lines) == {"S2 tracking", "S2 tail", "S2 height", "S2 stance_width"}
        tracking = lines.pop("S2 tracking")
        assert to_rgba(tracking.get_color()) == to_rgba("black")
        others = {label: to_rgba(line.get_color()) for label, line in lines.items()}
        assert len(set(others.values())) == 1, "the three wrapped terms keep their one shared tab10 colour"
        assert to_rgba("black") not in others.values()
        assert all(tracking.get_linestyle() == line.get_linestyle() for line in lines.values())
        assert all(tracking.get_linewidth() > line.get_linewidth() for line in lines.values())

    def test_every_panel_is_drawn_and_none_measures_transport_cost_or_gait(self, tmp_path):
        """Every panel draws from a full diagnostics.npz and a row's lone panel spans it.

        A file that still holds a finite prey distance and strike success adds no row: the hunt's
        row left with the hunt (decision D-D59). No panel claims a cost of transport or a gait symmetry. The two deleted panels drew
        rollout means that measure neither: |reward_energy| (an action penalty) over forward
        speed floored at 0.01 m/s, and the left/right contact-force balance with its mean
        labelled a stride frequency (an in-phase hop scored 1.0).
        """
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        from environments.shared.visualization import plot_diagnostics_graphs

        ts = np.array([50000, 100000, 150000])
        np.savez(
            str(tmp_path / "diagnostics.npz"),
            timesteps=ts,
            forward_vel=np.array([0.5, 1.0, 1.2]),
            pelvis_height=np.array([0.8, 0.85, 0.84]),
            reward_energy=np.array([-0.1, -0.2, -0.2]),
            reward_forward=np.array([0.5, 1.0, 1.2]),
            l_foot_contact=np.array([200.0, 150.0, 160.0]),
            r_foot_contact=np.array([200.0, 150.0, 140.0]),
            heading_alignment=np.array([0.9, 0.95, 0.97]),
            heading_alignment_std=np.array([0.1, 0.05, 0.02]),
            distance_traveled=np.array([0.5, 2.3, 3.0]),
            drift_distance=np.array([0.1, 0.3, 0.4]),
            prey_distance=np.array([5.0, 4.5, 4.0]),
            strike_success=np.array([0.0, 0.1, 0.2]),
            term_timesteps=ts,
            term_fallen=np.array([0.5, 0.2, 0.1]),
        )
        stage_configs = {"locomote": {"name": "Locomote", "env_kwargs": {"forward_vel_weight": 1.0}}}

        fig1, fig2 = plot_diagnostics_graphs(
            [("locomote", tmp_path)],
            stage_configs,
            model_id=ModelId("velociraptor_mongoliensis", "anatomical"),
            algorithm="ppo",
            show=False,
        )

        health, behavior = _panels(fig1), _panels(fig2)
        assert set(health) == {"Termination Breakdown", "Pelvis Height", "Reward Decomposition"}
        assert set(behavior) == {
            "Heading Alignment",
            "Distance Traveled (path length)",
            "Drift Distance (displacement from spawn)",
        }
        for title, ax in {**health, **behavior}.items():
            assert _drawn(ax), f"{title} panel is empty"
        assert health["Reward Decomposition"].get_subplotspec().colspan == range(2)
        assert behavior["Distance Traveled (path length)"].get_subplotspec().colspan == range(2)
        titles_and_labels = [text for ax in fig1.axes + fig2.axes for text in (ax.get_title(), ax.get_ylabel())]
        for removed in ("Cost of Transport", "Gait Symmetry", "Stride"):
            assert not any(removed in text for text in titles_and_labels), removed
        plt.close("all")

    @pytest.mark.parametrize(
        ("recorded", "blank", "n_axes"),
        [
            # Allosaurus: no heading alignment.
            ({}, "Heading Alignment", 3),
            # A pre-D-D59 file with a finite prey distance: no hunting row (it left with the hunt), nothing blank.
            ({"heading_alignment": [0.98, 0.99, 0.97], "prey_distance": [7.2, 7.7, 7.3]}, None, 3),
        ],
    )
    def test_all_nan_series_add_no_row_and_say_no_data(self, tmp_path, recorded, blank, n_axes):
        """A real diagnostics.npz holds every info key, all-NaN where the env never emits it.

        Key presence adds no row, the full-width top row is the distance every species records, and
        a panel no stage recorded says so instead of drawing blank.
        """
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        from environments.shared.diagnostics import DiagnosticsCallback
        from environments.shared.visualization import plot_diagnostics_graphs

        ts = np.array([50000, 100000, 150000])
        series = {key: np.full(len(ts), np.nan) for key in DiagnosticsCallback.INFO_KEYS}
        series.update(
            pelvis_height=np.array([0.8, 0.85, 0.84]),
            distance_traveled=np.array([0.5, 2.3, 3.0]),
            drift_distance=np.array([0.1, 0.3, 0.4]),
            heading_alignment_std=np.full(len(ts), np.nan),
        )
        series.update({key: np.array(values) for key, values in recorded.items()})
        np.savez(str(tmp_path / "diagnostics.npz"), timesteps=ts, **series)

        _, fig2 = plot_diagnostics_graphs(
            [("locomote", tmp_path)],
            {"locomote": {"name": "Locomote"}},
            model_id=ModelId("allosaurus_fragilis", "anatomical"),
            algorithm="ppo",
            show=False,
        )

        behavior = _panels(fig2)
        assert len(behavior) == n_axes
        assert behavior["Distance Traveled (path length)"].get_subplotspec().colspan == range(2)
        for title, ax in behavior.items():
            notes = [text.get_text() for text in ax.texts]
            if title == blank:
                assert not _drawn(ax) and notes == ["No data recorded"], title
            else:
                assert _drawn(ax) and not notes, title
        plt.close("all")

    def test_handles_empty_diagnostics(self, tmp_path):
        matplotlib.use("Agg")

        from environments.shared.visualization import plot_diagnostics_graphs

        stage_configs = {1: {"name": "Balance"}}

        fig1, fig2 = plot_diagnostics_graphs(
            [(1, tmp_path)],
            stage_configs,
            model_id=ModelId("velociraptor_mongoliensis", "anatomical"),
            algorithm="ppo",
            save_dir=tmp_path,
            show=False,
        )

        # Files still created (with empty/"no data" plots)
        assert (tmp_path / "locomotion_health.png").exists()
        assert (tmp_path / "behavioral_metrics.png").exists()


class TestPlotFootContacts:
    """Tests for plot_foot_contacts."""

    def test_bipedal_saves_png(self, tmp_path):
        matplotlib.use("Agg")

        from environments.shared.visualization import plot_foot_contacts

        ts = np.array([50000, 100000, 150000])
        np.savez(
            str(tmp_path / "diagnostics.npz"),
            timesteps=ts,
            r_foot_contact=np.array([0.5, 0.8, 0.3]),
            l_foot_contact=np.array([0.3, 0.6, 0.7]),
        )

        stage_configs = {1: {"name": "Balance"}}
        save_path = tmp_path / "foot_contacts.png"

        fig = plot_foot_contacts(
            [(1, tmp_path)],
            stage_configs,
            model_id=ModelId("velociraptor_mongoliensis", "anatomical"),
            algorithm="ppo",
            save_path=save_path,
            show=False,
        )

        assert save_path.exists()
        assert save_path.stat().st_size > 0
        # Bipedal: single axes (no diagonal pair subplot)
        assert len(fig.axes) == 1

    def test_biped_with_nan_quadruped_keys_gets_no_diagonal_panel(self, tmp_path):
        """The real biped npz CONTAINS rr/rl keys, as all-NaN series.

        DiagnosticsCallback saves every info key for every species, so key
        presence is not evidence of quadrupedal data. Keying the layout off
        ``key in diag`` rendered an empty "diagonal pair" panel for bipeds and
        routed their two lines through the four-foot branch under FR/FL
        labels (narrow-tolerance postmortem, item 6). The fixture above omits
        the keys entirely, which is why it never caught this.
        """
        matplotlib.use("Agg")

        from environments.shared.visualization import plot_foot_contacts

        ts = np.array([50000, 100000, 150000])
        nan_series = np.full(3, np.nan)
        np.savez(
            str(tmp_path / "diagnostics.npz"),
            timesteps=ts,
            r_foot_contact=np.array([0.5, 0.8, 0.3]),
            l_foot_contact=np.array([0.3, 0.6, 0.7]),
            rr_foot_contact=nan_series,
            rl_foot_contact=nan_series,
        )

        stage_configs = {1: {"name": "Balance"}}
        save_path = tmp_path / "foot_contacts.png"

        fig = plot_foot_contacts(
            [(1, tmp_path)],
            stage_configs,
            model_id=ModelId("tyrannosaurus_rex", "anatomical"),
            algorithm="ppo",
            save_path=save_path,
            show=False,
        )

        assert save_path.exists()
        assert len(fig.axes) == 1
        # And the two real feet are plotted under biped labels, not FR/FL.
        labels = [line.get_label() for line in fig.axes[0].get_lines()]
        assert any("Right" in label for label in labels)
        assert not any("FR" in label for label in labels)

    def test_quadrupedal_saves_png_with_diagonal_pairs(self, tmp_path):
        matplotlib.use("Agg")

        from environments.shared.visualization import plot_foot_contacts

        ts = np.array([50000, 100000, 150000])
        np.savez(
            str(tmp_path / "diagnostics.npz"),
            timesteps=ts,
            r_foot_contact=np.array([0.5, 0.8, 0.3]),
            l_foot_contact=np.array([0.3, 0.6, 0.7]),
            rr_foot_contact=np.array([0.4, 0.7, 0.2]),
            rl_foot_contact=np.array([0.6, 0.5, 0.8]),
        )

        stage_configs = {2: {"name": "Locomote"}}
        save_path = tmp_path / "foot_contacts.png"

        fig = plot_foot_contacts(
            [(2, tmp_path)],
            stage_configs,
            model_id=ModelId("brachiosaurus_altithorax", "anatomical"),
            algorithm="ppo",
            save_path=save_path,
            show=False,
        )

        assert save_path.exists()
        assert save_path.stat().st_size > 0
        # Quadrupedal: 2 subplots (individual feet + diagonal pairs)
        assert len(fig.axes) == 2

    def test_handles_missing_diagnostics(self, tmp_path):
        matplotlib.use("Agg")

        from environments.shared.visualization import plot_foot_contacts

        stage_configs = {1: {"name": "Balance"}}
        save_path = tmp_path / "foot_contacts.png"

        plot_foot_contacts(
            [(1, tmp_path)],
            stage_configs,
            model_id=ModelId("tyrannosaurus_rex", "anatomical"),
            algorithm="ppo",
            save_path=save_path,
            show=False,
        )

        assert save_path.exists()


class TestPlotStanceDiagnostics:
    def test_saves_stance_dashboard_when_fields_exist(self, tmp_path):
        matplotlib.use("Agg")

        from environments.shared.visualization import plot_stance_diagnostics

        np.savez(
            str(tmp_path / "diagnostics.npz"),
            timesteps=np.array([50000, 100000]),
            bilateral_support_duty=np.array([0.5, 0.9]),
            single_support_duty=np.array([0.5, 0.1]),
            foot_load_imbalance=np.array([0.3, 0.1]),
            r_foot_load_share=np.array([0.65, 0.55]),
            head_tip_z=np.array([0.6, 0.7]),
            pelvis_height=np.array([0.8, 0.9]),
            drift_distance=np.array([0.2, 0.1]),
            pelvis_yaw_vel=np.array([0.1, 0.05]),
        )
        save_path = tmp_path / "stance_diagnostics.png"
        fig = plot_stance_diagnostics(
            [(1, tmp_path)],
            {1: {"name": "Balance"}},
            model_id=ModelId("tyrannosaurus_rex", "anatomical"),
            algorithm="ppo",
            save_path=save_path,
            show=False,
        )

        assert fig is not None
        assert save_path.exists()
        panels = _panels(fig)
        assert "Drift (m)" in panels
        assert "Legacy angular velocity · source varies" in panels
        assert "legacy threshold unknown" in panels["Touch support by side"].lines[0].get_label()

    def test_standard_and_reward_duties_have_separate_thresholds_and_gyro_has_units(self, tmp_path):
        from environments.shared.visualization import plot_stance_diagnostics

        np.savez(
            tmp_path / "diagnostics.npz",
            timesteps=[10, 20],
            unsupported_duty=[1, 1],
            standard_touch_unsupported_duty=[0, 0],
            standard_touch_threshold_n=[0.1, 0.1],
            touch_reward_unsupported_duty=[1, 1],
            touch_reward_max_foot_n=[475.295, 475.295],
            touch_reward_threshold_n=[581.615, 581.615],
            touch_min_window_s=[0.01, 0.01],
            root_gyro_z_rad_s=[-2, 2],
            root_abs_gyro_z_rad_s=[2, 2],
            pelvis_yaw_vel=[-2, 2],
        )
        fig = plot_stance_diagnostics(
            [(1, tmp_path)], {}, ModelId("allosaurus_fragilis", "anatomical"), "ppo", show=False
        )
        panels = _panels(fig)
        (standard,) = panels["Touch support by side"].lines
        (reward,) = panels["Reward touch duty"].lines
        assert "10 ms min, per foot > 0.1 N" in standard.get_label()
        assert "max > 581." in reward.get_label()
        assert list(standard.get_ydata()) == [0, 0] and list(reward.get_ydata()) == [1, 1]
        signed, absolute = panels["Root gyro · local frame (rad/s)"].lines
        assert list(signed.get_ydata()) == [-2, 2] and list(absolute.get_ydata()) == [2, 2]

    def test_returns_none_without_stance_fields(self, tmp_path):
        matplotlib.use("Agg")

        from environments.shared.visualization import plot_stance_diagnostics

        np.savez(
            str(tmp_path / "diagnostics.npz"),
            timesteps=np.array([50000, 100000]),
            r_foot_contact=np.array([1.0, 1.0]),
            l_foot_contact=np.array([1.0, 1.0]),
            pelvis_height=np.array([0.8, 0.9]),
            drift_distance=np.array([0.2, 0.1]),
        )
        result = plot_stance_diagnostics(
            [(1, tmp_path)],
            {1: {"name": "Balance"}},
            model_id=ModelId("tyrannosaurus_rex", "anatomical"),
            algorithm="ppo",
            save_path=tmp_path / "stance_diagnostics.png",
            show=False,
        )

        assert result is None
        assert not (tmp_path / "stance_diagnostics.png").exists()

    def test_four_foot_stance_ignores_unavailable_biped_fields(self, tmp_path):
        from environments.shared.visualization import plot_stance_diagnostics

        np.savez(
            tmp_path / "diagnostics.npz",
            timesteps=[10, 20],
            **{f"{foot}_foot_load_share": [0.25, 0.25] for foot in ("fr", "fl", "rr", "rl")},
            r_foot_load_share=[np.nan, np.nan],
            alternation_ratio=[0.8, 1.0],
            foot_load_imbalance=[0.1, 0.0],
        )
        fig = plot_stance_diagnostics(
            [(1, tmp_path)],
            {1: {"name": "Hold"}},
            model_id=ModelId("brachiosaurus_altithorax", "anatomical"),
            algorithm="ppo",
            show=False,
        )
        panels = _panels(fig)
        assert len(panels["Touch load share per foot"].lines) == 4
        assert _drawn(panels["Left/right load"])
        assert _drawn(panels["Touchdown alternation"])

    def test_returns_none_for_legacy_front_pair_without_per_foot_support(self, tmp_path):
        matplotlib.use("Agg")

        from environments.shared.visualization import plot_stance_diagnostics

        np.savez(
            str(tmp_path / "diagnostics.npz"),
            timesteps=np.array([50000, 100000]),
            r_foot_contact=np.array([1.0, 1.0]),
            l_foot_contact=np.array([2.0, 2.0]),
        )
        result = plot_stance_diagnostics(
            [(1, tmp_path)],
            {1: {"name": "Balance"}},
            model_id=ModelId("brachiosaurus_altithorax", "anatomical"),
            algorithm="ppo",
            save_path=tmp_path / "stance_diagnostics.png",
            show=False,
        )

        assert result is None
        assert not (tmp_path / "stance_diagnostics.png").exists()


def _gate_progress(stage_dir, *, every_group=True):
    """A synthetic ``gate_progress.npz`` of five evaluations: every panel's keys, or the reward keys only."""
    import numpy as np

    steps = np.arange(1, 6) * 131_072
    ramp = np.linspace(0.1, 0.5, 5)
    keys = {"timesteps": steps, "mean_reward": 100.0 * ramp, "full_horizon_fraction": np.ones(5)}
    if every_group:
        keys.update(
            {
                "r_sole_cop_fore_aft": ramp,
                "l_sole_cop_fore_aft": ramp - 0.05,
                "r_foot_cop_fore_aft": ramp + 0.1,
                "max_sole_cop_fore_aft_mean": ramp,  # a panel key, never a foot
                "max_sole_cop_fore_aft_over_bar_fraction": np.array([0.0, 0.0, 0.1, 0.3, np.nan]),
                "screen_v2_clean_lcb": np.array([0.1, 0.3, 0.5, 0.6, np.nan]),
                "com_fore_aft_mean_m": -0.01 + 0.01 * ramp,
                "xcom_toe_margin_min_m": 0.06 - 0.05 * ramp,
                "leg_dc_l_minus_r_ankle_deg": ramp,
                "leg_dc_l_r_mean_ankle_deg": -ramp,
                "leg_q_l_minus_r_ankle_deg": ramp / 2,
                "action_dc_per_actuator": np.zeros((5, 3)),  # a matrix: not a series
            }
        )
    stage_dir.mkdir(parents=True, exist_ok=True)
    np.savez(stage_dir / "gate_progress.npz", **keys)
    return stage_dir


class TestPlotGateProgress:
    def test_one_panel_per_group_with_the_declared_bars(self, tmp_path):
        pytest.importorskip("matplotlib")
        from environments.shared.visualization import _gate_progress_groups, plot_gate_progress

        stage_dir = _gate_progress(tmp_path / "run" / "01_hold")
        out = tmp_path / "figure.png"
        figure = plot_gate_progress(
            stage_dir,
            curriculum_kwargs={"max_sole_cop_fore_aft": 0.8, "min_clean_hold_lcb": 0.8},
            model_id=ModelId("tyrannosaurus_rex", "anatomical"),
            save_path=out,
        )
        assert out.stat().st_size > 0
        import numpy as np

        with np.load(stage_dir / "gate_progress.npz") as data:
            groups = _gate_progress_groups(tuple(key for key in data.files if data[key].ndim == 1))
        assert list(groups) == ["reward", "cop", "over_bar", "screen", "balance", "leg_dc"]
        assert "max_sole_cop_fore_aft_mean" not in groups["cop"]
        assert len([axis for axis in figure.axes if axis.get_ylabel() != "full-horizon fraction"]) == 6

    def test_a_reward_only_file_draws_one_panel_and_no_file_draws_none(self, tmp_path):
        pytest.importorskip("matplotlib")
        from environments.shared.visualization import plot_gate_progress

        stage_dir = _gate_progress(tmp_path / "plain", every_group=False)
        figure = plot_gate_progress(stage_dir, save_path=tmp_path / "plain.png")
        assert len(figure.axes) == 2  # the reward panel and its full-horizon twin
        assert plot_gate_progress(tmp_path / "missing") is None

    def test_the_script_writes_to_the_current_directory_and_refuses_the_run_directory(
        self, tmp_path, monkeypatch, capsys
    ):
        pytest.importorskip("matplotlib")
        import json

        from environments.shared.scripts import plot_gate_progress as script

        run = tmp_path / "run"
        stage_dir = _gate_progress(run / "01_hold")
        (run / "provenance.json").write_text(json.dumps({"run_id": "test"}), encoding="utf-8")
        (stage_dir / "stage_config.json").write_text(
            json.dumps(
                {
                    "species": "tyrannosaurus_rex",
                    "embodiment": "anatomical",
                    "curriculum": {"max_sole_cop_fore_aft": 0.8},
                }
            ),
            encoding="utf-8",
        )
        elsewhere = tmp_path / "elsewhere"
        elsewhere.mkdir()
        monkeypatch.chdir(elsewhere)
        assert script.main([str(stage_dir)]) == 0
        assert (elsewhere / "gate_progress_01_hold.png").stat().st_size > 0
        before = sorted(path.relative_to(run) for path in run.rglob("*"))
        for inside in (run / "figure.png", stage_dir / "figures" / "gate_progress.png"):
            assert script.main([str(stage_dir), "--out", str(inside)]) == 2
            message = capsys.readouterr().err
            assert str(inside.resolve()) in message
            assert "verification rejects unlisted artifacts" in message
            assert "outside the run" in message
        assert sorted(path.relative_to(run) for path in run.rglob("*")) == before  # nothing written into the run
        assert script.main([str(tmp_path / "missing")]) == 1

    def test_plot_gate_progress_closes_figure_when_savefig_fails(self, tmp_path, monkeypatch):
        matplotlib = pytest.importorskip("matplotlib")
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.figure import Figure

        from environments.shared.visualization import plot_gate_progress

        plt.close("all")
        stage_dir = _gate_progress(tmp_path / "fail_save", every_group=False)
        monkeypatch.setattr(Figure, "savefig", lambda *a, **k: (_ for _ in ()).throw(OSError("disk full")))

        with pytest.raises(OSError, match="disk full"):
            plot_gate_progress(stage_dir, save_path=tmp_path / "out.png", show=True)
        assert plt.get_fignums() == []

    def test_plot_command_tracking_handles_empty_episode_rows_without_index_error(self, tmp_path, monkeypatch):
        matplotlib = pytest.importorskip("matplotlib")
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        from environments.shared.reporting import command_tracking_trace
        from environments.shared.visualization import plot_command_tracking

        plt.close("all")
        stage_dir = tmp_path / "02_locomote"
        stage_dir.mkdir()
        monkeypatch.setattr(command_tracking_trace, "read_command_tracking_trace", lambda _path: [])
        monkeypatch.setattr(command_tracking_trace, "trace_rows_of", lambda _trace, _report: [])
        monkeypatch.setattr(command_tracking_trace, "trace_episodes", lambda _rows: [(3042, "cruise", [])])

        fig = plot_command_tracking(stage_dir, show=False)
        assert fig is not None
        assert "commanded n/a" in fig.axes[0].get_title()
        assert plt.get_fignums() == []
