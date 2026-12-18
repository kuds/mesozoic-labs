"""Human-readable stage and run summary text files.

Both are published with :func:`~environments.shared.file_io.atomic_write_text`:
a reclaim mid-write leaves the previous file (or none), never a truncated
summary that a later bundle save would hash into its manifest.
"""

from __future__ import annotations

import math
from datetime import datetime
from pathlib import Path
from typing import Any

from ..curriculum.command_tracking_gate import COMMAND_TRACKING_GATE_KIND, WALK_PROFILE
from ..curriculum.hold_panel import HOLD_STATISTICS
from ..episode_outcome import course_summary
from ..file_io import atomic_write_text
from ..model_id import ModelId
from ..run_layout import stage_file
from ..species_names import model_display_name
from ..stage_manifest import stage_display_name
from .formatting import format_duration, format_metric, hold_panel_line


def _hold_lines(results: dict[str, Any]) -> list[str]:
    """The admitted Hold panel, apart from the generic checkpoint evaluations."""
    keys = HOLD_STATISTICS.get(str(results.get("gate_kind")))
    if not keys or not (line := hold_panel_line(results)):
        return []
    count, _, bound = keys
    return [
        f"  {line}",
        f"  Clean at every heading  {results[count]}/{results['stance_observed_seeds']} reset seeds  ·  "
        f"LCB95 {format_metric('fraction', results[bound])}  ·  "
        f"required ≥ {results['clean_stance_lcb_threshold']}",
    ]


def _forward_velocity(results: dict[str, Any]) -> str:
    """``mean +/- std m/s``, or ``not measured`` when the panel did not run.

    The velocity keys are absent (never zero) when no post-training panel
    measured them, and a summary that printed ``0.00 m/s`` for that case was
    indistinguishable from a policy that stood still (review ER4).
    """
    mean_vel = results.get("mean_forward_vel")
    if mean_vel is None or mean_vel == "":
        return "not measured"
    return f"{format_metric('m/s', mean_vel, results.get('std_forward_vel'))} m/s"


def _command_tracking_lines(results: dict[str, Any]) -> list[str]:
    """A ``command_tracking/v1`` stage's family statistics (decision D-D61), or nothing for another kind.

    The numbers are the ``command_*`` stage-result keys the judge re-derived
    from an admitted report (``stage_artifacts._apply_stage_gate`` copies
    nothing from a refused one); an unrecorded number prints as ``n/a``.
    """
    if results.get("gate_kind") != COMMAND_TRACKING_GATE_KIND or not results.get("command_profile"):
        return []

    def shown(key: str, spec: str = ".4f") -> str:
        value = results.get(key)
        if value is None or value == "" or isinstance(value, bool):
            return "n/a"
        if not isinstance(value, (int, float)):
            return str(value)
        if spec == "d":
            return str(int(value)) if float(value).is_integer() else str(value)
        return format(value, spec)

    profile = results["command_profile"]
    lines = [f"  Profile:      {profile} ({shown('command_n_episodes', 'd')} panel episodes)"]
    if profile == WALK_PROFILE:
        lines.append(
            f"  Cruise:       {shown('command_cruise_successes', 'd')}/{shown('command_cruise_episodes', 'd')} "
            f"successful; success LCB95 {shown('command_cruise_success_lcb')}, survival LCB95 "
            f"{shown('command_cruise_survival_lcb')}"
        )
        lines.append(
            f"  Stand:        {shown('command_stand_successes', 'd')}/{shown('command_stand_episodes', 'd')} "
            f"holding the stop ({shown('command_stand_success_fraction', '.3f')}); falls "
            f"{shown('command_stand_falls', 'd')}"
        )
    else:
        lines.append(
            f"  Follow:       {shown('command_follow_successes', 'd')}/{shown('command_follow_episodes', 'd')} "
            f"successful; success LCB95 {shown('command_follow_success_lcb')}, survival LCB95 "
            f"{shown('command_follow_survival_lcb')}"
        )
        if results.get("command_paired_delta_lcb") is not None:
            lines.append(f"  Reference:    paired success difference LCB95 {shown('command_paired_delta_lcb')}")
    if results.get("command_handoff_selected"):
        lines.append(f"  Handoff:      {results['command_handoff_selected']} (chosen by the gated statistic)")
    return lines


def write_stage_summary(
    stage_dir,
    results_dict: dict[str, Any],
    model_id: ModelId,
    algorithm: str,
    *,
    evaluation_episodes: int | None = None,
) -> Path:
    """Write a text summary for a single completed stage to its directory.

    *evaluation_episodes* is the size of the panel the ``best_model_*``
    results were rolled on (``stage_artifacts.EVALUATION_PANEL_EPISODES``
    from :func:`~environments.shared.reporting.generate_stage_artifacts`);
    without it the best-model section states no episode count.  The success
    rate line appears only when the panel measured one (a model that declares
    success keys).

    Returns the path to the written summary file.
    """
    from ..config import get_library_version

    summary_path = stage_file(stage_dir, "stage_summary.txt")
    lines = [
        f"Mesozoic Labs: Stage {results_dict['stage']} Summary",
        "=" * 50,
        "",
        f"Model:          {model_display_name(model_id)}",
        f"Stage:          {results_dict['stage']} ({stage_display_name(results_dict['stage'], results_dict['name'])})",
        f"Description:    {results_dict['description']}",
        f"Algorithm:      {algorithm}",
        f"Version:        {get_library_version()}",
        f"Date:           {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"Timesteps:      {results_dict['timesteps']:,}",
        f"Duration:       {format_duration(results_dict['duration_seconds'])}",
    ]
    lines.extend(_evaluation_lines(results_dict, evaluation_episodes=evaluation_episodes))
    lines.extend(_gate_lines(results_dict))
    summary_text = "\n".join(lines) + "\n"
    atomic_write_text(summary_path, summary_text)
    return summary_path


def _episode_length(mean: Any, std: Any, dt: Any) -> str:
    """Never assume a 100 Hz control clock for an unrecorded duration."""
    if mean in (None, ""):
        return "unavailable (episode length missing)"
    duration = "control interval unavailable"
    if type(dt) in (int, float) and math.isfinite(dt) and dt > 0:
        duration = f"{mean * dt:.2f}s sim time"
    return f"{format_metric('steps', mean, std)} steps ({duration})"


def _evaluation_lines(results_dict: dict[str, Any], *, evaluation_episodes: int | None = None) -> list[str]:
    """Both summary files present the same checkpoint roles, units and evidence."""
    sim_dt = results_dict.get("sim_dt")
    mean_len = results_dict.get("mean_episode_length")
    std_len = results_dict.get("std_episode_length")
    evaluation_episodes = results_dict.get("selected_panel_episodes", evaluation_episodes)
    lines = [
        "Episode means +/- population SD across episodes",
        "Forward velocity projects root XY velocity onto the command heading, or spawn heading without commands.",
        f"Final eval:     {format_metric('reward', results_dict.get('mean_reward'), results_dict.get('std_reward'))}",
        f"Final length:  {_episode_length(mean_len, std_len, sim_dt)}",
        f"Final fwd vel:    {_forward_velocity(results_dict)}",
    ]
    import numbers

    def _present(value: Any) -> bool:
        return value is not None and value != ""

    if _present(results_dict.get("final_panel_episodes")):
        lines.append(f"Final evaluation sample size {results_dict['final_panel_episodes']} episodes")
    if _present(results_dict.get("mean_distance_traveled")):
        lines.append(f"Mean episode XY path length {format_metric('m', results_dict['mean_distance_traveled'])} m")
    if _present(results_dict.get("course_eligible_starts")):
        lines.append(f"Final model · {course_summary(results_dict)}")
    if screen := results_dict.get("last_training_screen"):
        lines.append(
            f"Last training screen at {screen['timesteps']:,} steps ({screen['episodes']} episodes)  "
            f"{format_metric('reward', screen['mean_reward'], screen['std_reward'])} reward, "
            f"{_episode_length(screen['mean_episode_length'], screen['std_episode_length'], sim_dt)}"
        )
    if aux := results_dict.get("diagnostic_panel"):
        lines.append(f"Separate diagnostic panel ({aux.get('checkpoint') or 'checkpoint unrecorded'})")
        lines.append(f"  Forward velocity  {_forward_velocity(aux)}")
        if _present(aux.get("mean_distance_traveled")):
            lines.append(f"  Mean episode XY path length {format_metric('m', aux['mean_distance_traveled'])} m")
        if _present(aux.get("course_eligible_starts")):
            lines.append(f"  {course_summary(aux)}")
    best_r = results_dict.get("best_eval_reward", "")
    if _present(best_r):
        best_s = results_dict.get("best_eval_std", "")
        best_ts = results_dict.get("best_eval_timestep", "")
        best_len = results_dict.get("best_eval_length", "")
        best_len_s = results_dict.get("best_eval_std_length", "")
        ts_label = (
            f"  (at {int(best_ts):,} steps)"
            if isinstance(best_ts, numbers.Integral) and not isinstance(best_ts, bool)
            else ""
        )
        lines.append(f"Peak training eval:      {format_metric('reward', best_r, best_s)}{ts_label}")
        if _present(best_len):
            lines.append(f"Length at peak: {_episode_length(best_len, best_len_s, sim_dt)}")
    bm_r = results_dict.get("best_model_reward", "")
    if _present(bm_r):
        bm_s = results_dict.get("best_model_std_reward", "")
        bm_len = results_dict.get("best_model_length", "")
        bm_len_s = results_dict.get("best_model_std_length", "")
        bm_vel = results_dict.get("best_model_fwd_vel", "")
        bm_vel_s = results_dict.get("best_model_std_fwd_vel", "")
        bm_sr = results_dict.get("best_model_success_rate", "")
        lines.append("")
        panel = f" ({evaluation_episodes} episodes)" if evaluation_episodes is not None else ""
        lines.append(f"Selected Checkpoint Evaluation{panel}")
        lines.append("-" * 40)
        lines.append(f"  Reward:       {format_metric('reward', bm_r, bm_s)}")
        if _present(bm_len):
            lines.append(f"  Ep length:    {_episode_length(bm_len, bm_len_s, sim_dt)}")
        if _present(bm_vel):
            lines.append(f"  Fwd vel:      {format_metric('m/s', bm_vel, bm_vel_s)} m/s")
        if _present(results_dict.get("best_model_distance")):
            lines.append(f"  Mean episode XY path length {format_metric('m', results_dict['best_model_distance'])} m")
        if _present(results_dict.get("best_model_course_eligible_starts")):
            lines.append(f"  Selected model · {course_summary(results_dict, 'best_model_')}")
        elif _present(bm_sr):
            lines.append(f"  Legacy success rate {bm_sr:.0%} (eligibility unrecorded)")
    _model_path = results_dict.get("model_path", "")
    if _model_path:
        _model_path = str(_model_path)
        if not Path(_model_path).suffix:
            _model_path += ".zip"
        lines.append(f"Selected model: {_model_path}")
        if "vecnorm_path" in results_dict:
            lines.append(f"VecNormalize:   {results_dict['vecnorm_path']}")
        lines.append("")

    return lines


def _gate_lines(results_dict: dict[str, Any]) -> list[str]:
    lines: list[str] = []
    # The gate verdict, and every criterion that did not hold. Written here
    # because this was the only stage artifact a human reads that did not
    # record it: `collected_results.csv` carries the boolean but not the
    # reasons, and the reasons otherwise existed only in the exception text
    # of a Colab cell -- which is exactly what is lost when the runtime
    # disconnects on gate failure. Run 20260802_203215 advanced on a verdict
    # no artifact contradicted; a stage summary that states the failing
    # criteria makes that contradiction visible without re-running anything.
    gate_passed = results_dict.get("publication_gate_passed", results_dict.get("gate_passed"))
    if gate_passed is not None:
        lines.append("Curriculum Gate")
        lines.append("-" * 40)
        lines.append(
            "  Non-advancing pilot (no pass criteria)"
            if results_dict.get("gate_kind") == "none/v1"
            else f"  Verdict:      {'PASS' if gate_passed else 'FAIL'}"
        )
        if results_dict.get("recovery_episodes"):
            lines.append(
                f"  Recovered every push and survived  {results_dict['recovery_successes']}/{results_dict['recovery_episodes']} episodes"
                f"  ·  LCB95 {format_metric('fraction', results_dict['recovery_success_lcb'])}"
            )
            lines.append(
                "  Lowest paired success difference LCB95 across required controls  "
                + format_metric("fraction", results_dict.get("recovery_paired_delta_lcb"))
            )
        lines.extend(_hold_lines(results_dict))
        lines.extend(_command_tracking_lines(results_dict))
        for failure in results_dict.get("gate_failures") or []:
            lines.append(f"  - {failure}")
        lines.append("")
    return lines


def write_training_summary(
    run_dir,
    stage_results_list: list[dict[str, Any]],
    model_id: ModelId,
    algorithm: str,
    seed: int,
    n_envs: int,
    quick_test: bool = False,
) -> Path:
    """Write a training summary text file to the run directory.

    Returns the path to the written summary file.
    """
    summary_path = Path(run_dir) / "training_summary.txt"
    total_duration = sum(r["duration_seconds"] for r in stage_results_list)

    lines = [
        "Mesozoic Labs Training Summary",
        "=" * 50,
        "",
        f"Model:          {model_display_name(model_id)}",
        f"Algorithm:      {algorithm}",
        f"Date:           {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"Seed:           {seed}",
        f"Quick test:     {quick_test}",
        f"Parallel envs:  {n_envs}",
        f"Run directory:  {run_dir}",
        "",
    ]

    for r in stage_results_list:
        lines.extend(
            [
                f"Stage {r['stage']}: {stage_display_name(r['stage'], r['name'])}",
                f"  Description:    {r['description']}",
                f"  Timesteps:      {r['timesteps']:,}",
                f"  Duration:       {format_duration(r['duration_seconds'])}",
            ]
        )
        lines.extend(f"  {line}" if line else "" for line in _evaluation_lines(r) + _gate_lines(r))
        lines.append("")

    lines.extend(
        [
            "-" * 50,
            f"Total training time: {format_duration(total_duration)}",
        ]
    )

    summary_text = "\n".join(lines) + "\n"
    atomic_write_text(summary_path, summary_text)
    return summary_path
