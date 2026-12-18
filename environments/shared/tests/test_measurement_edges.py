"""Episode boundaries and incomplete measurements across traces, saved records and rendered views."""

import numpy as np
import pytest

from environments.shared.config import load_stage_config
from environments.shared.episode_ledger import EpisodeLedger
from environments.shared.gait.body_telemetry import BodyLayout, episode_body_telemetry
from environments.shared.gait.morphology import Morphology
from environments.shared.gait.recorder import SubstepContactRecorder
from environments.shared.model_id import ModelId
from environments.shared.reporting.training_history import load_run_history, most_named
from environments.shared.species_registry import env_class
from environments.shared.visualization import plot_training_curves

MODEL = ModelId("tyrannosaurus_rex", "anatomical")


def test_reset_preserves_opposite_signs_without_adding_drift_or_jerk(tmp_path):
    kwargs = {**load_stage_config(MODEL, "hold")["env_kwargs"], "max_episode_steps": 4}
    ledger = EpisodeLedger(tmp_path / "eval_episodes.csv", fixed_columns=("timesteps", "episode"))
    displacements = []
    with env_class(MODEL)(**kwargs) as env:
        morphology = Morphology.from_env(env, MODEL)
        layout = BodyLayout.from_env(env, morphology)
        tail = layout.actuator_names.index("tail_3_pitch_act")
        with SubstepContactRecorder(env, morphology) as recorder:
            for episode, sign in enumerate((1, -1)):
                # Move the spawn far enough to expose any use of the previous episode's position.
                if episode:
                    env.model.key_qpos[:, :2] += [2.0, -3.0]
                env.reset(seed=3042 + episode)
                positions = [env.data.qpos[:2].copy()]
                command = np.zeros(env.model.nu, dtype=np.float32)
                command[tail] = sign
                for _ in range(4):
                    _, reward, terminated, truncated, info = env.step(command)
                    recorder.end_step(command, reward)
                    positions.append(env.data.qpos[:2].copy())
                    assert info["action_jerk"] == info["reward_action_jerk"] == 0
                assert truncated and not terminated
                path = np.linalg.norm(np.diff(positions, axis=0), axis=1).sum()
                assert info["distance_traveled"] == pytest.approx(path)
                assert info["xy_displacement_m"] == pytest.approx(np.linalg.norm(positions[-1] - positions[0]))

                # Reward drift and the recorder both use the last substep's body pose.
                trace = recorder.end_episode(terminated=terminated, truncated=truncated)
                displacements.append(np.linalg.norm(trace.root_pos[-1, :2] - positions[0]))
                assert info["drift_distance"] == pytest.approx(displacements[-1])
                body = episode_body_telemetry(trace, layout, settle_steps=0)
                assert body["window_displacement_m"] == pytest.approx(displacements[-1])
                assert body["action_delta_mean"] == 0
                assert body["tail_3_pitch_act_command_mean"] == sign
                ledger.extend([dict(timesteps=100, episode=episode, length=trace.length, cause="truncated", **body)])

    assert ledger.write()
    history = load_run_history(tmp_path, read_std=False)
    assert history.column("window_displacement_m") == pytest.approx([np.mean(displacements)])
    (directions,) = history.evaluations["rail_named"]
    assert directions == {"tail_3_pitch_act +": 1, "tail_3_pitch_act -": 1}
    assert most_named(directions) == "tail_3_pitch_act +/-"


def test_a_final_step_fall_and_missing_causes_have_distinct_history_and_plot_outcomes(tmp_path):
    steps = [10, 20, 30, 40, 50]
    rewards = [[1, 3], [2, 4], [100, np.nan], [4, 6], [5, 7]]
    causes = [["truncated", cause] for cause in ("fallen", " Unknown ", "none", "nan", "truncated ")]
    ledger = EpisodeLedger(tmp_path / "eval_episodes.csv", fixed_columns=("timesteps", "episode"))
    ledger.extend(
        # A historical length-only flag cannot fill in a missing cause or override a fall.
        {
            "timesteps": step,
            "episode": episode,
            "length": 80,
            "cause": cause,
            "full_horizon": 1,
            "return": values[episode],
        }
        for step, panel, values in zip(steps, causes, rewards)
        for episode, cause in enumerate(panel)
    )
    assert ledger.write()
    np.savez(
        tmp_path / "evaluations.npz",
        timesteps=steps,
        max_episode_steps=80,
        ep_lengths=np.full((5, 2), 80),
        termination_causes=causes,
        results=rewards,
    )
    history = load_run_history(tmp_path, read_std=False)
    np.testing.assert_equal(history.series("full_horizon"), [1, np.nan, np.nan, np.nan, 2])
    np.testing.assert_equal(history.series("falls"), [1, np.nan, np.nan, np.nan, 0])

    figure = plot_training_curves([(1, tmp_path)], {1: {"name": "Hold"}}, MODEL, "ppo", show=False)
    panels = {axis.get_title(): axis for axis in figure.axes}
    survival = next(axis for title, axis in panels.items() if "survival" in title)
    (line,) = survival.lines
    np.testing.assert_equal(line.get_xdata(), steps)
    np.testing.assert_equal(line.get_ydata(), history.series("full_horizon") / 2)
    assert "3 unavailable" in survival.texts[0].get_text()
    np.testing.assert_equal(panels["Evaluation length"].lines[0].get_ydata(), [80] * 5)
    np.testing.assert_equal(history.series("mean_return_n"), [2, 2, 1, 2, 2])
    np.testing.assert_equal(history.series("mean_return"), [2, 3, np.nan, 5, 6])
    np.testing.assert_equal(panels["Evaluation return"].lines[0].get_ydata(), history.series("mean_return"))


def test_invalid_lengths_leave_gaps_without_losing_the_return(tmp_path):
    lengths = [80, 0, np.nan, 81, 1.5, 80]
    steps = np.arange(1, len(lengths) + 1) * 100
    ledger = EpisodeLedger(tmp_path / "eval_episodes.csv", fixed_columns=("timesteps", "episode"))
    ledger.extend(
        dict(timesteps=step, episode=0, length=length, cause="truncated", full_horizon=1)
        for step, length in zip(steps, lengths)
    )
    assert ledger.write()
    np.savez(
        tmp_path / "evaluations.npz",
        timesteps=steps,
        max_episode_steps=80,
        ep_lengths=np.array(lengths)[:, None],
        termination_causes=[["truncated"]] * len(steps),
        results=steps[:, None],
    )
    history = load_run_history(tmp_path, read_std=False)
    expected = np.array([1, np.nan, np.nan, np.nan, np.nan, 1])
    np.testing.assert_equal(history.series("full_horizon"), expected)
    figure = plot_training_curves([(1, tmp_path)], {1: {"name": "Hold"}}, MODEL, "ppo", show=False)
    panels = {axis.get_title(): axis for axis in figure.axes}
    survival = next(axis for title, axis in panels.items() if "survival" in title)
    np.testing.assert_equal(survival.lines[0].get_ydata(), expected)
    np.testing.assert_equal(panels["Evaluation length"].lines[0].get_ydata(), expected * 80)
    np.testing.assert_equal(panels["Evaluation return"].lines[0].get_ydata(), steps)
