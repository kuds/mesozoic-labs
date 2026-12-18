"""Human-readable stage details and run overviews, published atomically."""

from __future__ import annotations

import math
import numbers
from datetime import datetime
from pathlib import Path
from typing import Any

from ..curriculum.command_tracking_gate import COMMAND_TRACKING_GATE_KIND, WALK_PROFILE
from ..curriculum.hold_panel import HOLD_STATISTICS
from ..episode_outcome import course_summary
from ..file_io import atomic_write_text
from ..model_id import ModelId
from ..result_scope import panel_label
from ..run_layout import StageLayout, stage_file
from ..species_names import model_display_name
from ..stage_manifest import find_stage_dir, stage_display_name
from .formatting import format_duration, format_metric, hold_panel_line, parse_optional_bool
from .summaries import _stage_reference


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
    mean_vel = results.get("mean_forward_vel")
    if mean_vel is None or mean_vel == "":
        return "not measured"
    return f"{format_metric('m/s', mean_vel, results.get('std_forward_vel'))} m/s"


def _command_tracking_lines(results: dict[str, Any]) -> list[str]:
    """Admitted command-family statistics for the selected checkpoint."""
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
    family = "cruise" if profile == WALK_PROFILE else "follow"
    prefix = f"command_{family}_"
    lines = [
        f"  Profile:      {profile} ({shown('command_n_episodes', 'd')} panel episodes)",
        f"  {family.title()}:       {shown(prefix + 'successes', 'd')}/{shown(prefix + 'episodes', 'd')} "
        f"successful; success LCB95 {shown(prefix + 'success_lcb')}, survival LCB95 {shown(prefix + 'survival_lcb')}",
    ]
    if profile == WALK_PROFILE:
        lines.append(
            f"  Stand:        {shown('command_stand_successes', 'd')}/{shown('command_stand_episodes', 'd')} "
            f"holding the stop ({shown('command_stand_success_fraction', '.3f')}); falls "
            f"{shown('command_stand_falls', 'd')}"
        )
    elif results.get("command_paired_delta_lcb") is not None:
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
    """Write stage details using the recorded selected panel size when available."""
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


def _selected_reward(result: dict[str, Any]) -> str:
    return format_metric("reward", result.get("best_model_reward"), result.get("best_model_std_reward"))


def _final_reward(result: dict[str, Any]) -> str:
    return format_metric("reward", result.get("mean_reward"), result.get("std_reward"))


def _final_length(result: dict[str, Any]) -> str:
    return _episode_length(result.get("mean_episode_length"), result.get("std_episode_length"), result.get("sim_dt"))


def _course_lines(result: dict[str, Any]) -> list[str]:
    return [
        f"{role} model · {course_summary(result, prefix)}"
        for role, prefix in (("Final", ""), ("Selected", "best_model_"))
        if result.get(prefix + "course_eligible_starts") not in (None, "")
    ]


def _evaluation_lines(results_dict: dict[str, Any], *, evaluation_episodes: int | None = None) -> list[str]:
    sim_dt = results_dict.get("sim_dt")
    evaluation_episodes = results_dict.get("selected_panel_episodes", evaluation_episodes)
    lines = [
        "Episode means +/- population SD across episodes",
        "Forward velocity projects root XY velocity onto the command heading, or spawn heading without commands.",
        f"Final eval:     {_final_reward(results_dict)}",
        f"Final length:  {_final_length(results_dict)}",
        f"Final fwd vel:    {_forward_velocity(results_dict)}",
    ]

    def _present(value: Any) -> bool:
        return value is not None and value != ""

    if _present(results_dict.get("final_panel_episodes")):
        lines.append(f"Final evaluation sample size {results_dict['final_panel_episodes']} episodes")
    if _present(results_dict.get("mean_distance_traveled")):
        lines.append(f"Mean episode XY path length {format_metric('m', results_dict['mean_distance_traveled'])} m")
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
    if _present(results_dict.get("best_model_reward")):
        bm_len = results_dict.get("best_model_length", "")
        bm_len_s = results_dict.get("best_model_std_length", "")
        bm_vel = results_dict.get("best_model_fwd_vel", "")
        bm_vel_s = results_dict.get("best_model_std_fwd_vel", "")
        bm_sr = results_dict.get("best_model_success_rate", "")
        lines.append("")
        panel = f" ({evaluation_episodes} episodes)" if evaluation_episodes is not None else ""
        lines.append(f"Selected Checkpoint Evaluation{panel}")
        lines.append("-" * 40)
        lines.append(f"  Reward:       {_selected_reward(results_dict)}")
        if _present(bm_len):
            lines.append(f"  Ep length:    {_episode_length(bm_len, bm_len_s, sim_dt)}")
        if _present(bm_vel):
            lines.append(f"  Fwd vel:      {format_metric('m/s', bm_vel, bm_vel_s)} m/s")
        if _present(results_dict.get("best_model_distance")):
            lines.append(f"  Mean episode XY path length {format_metric('m', results_dict['best_model_distance'])} m")
        if _present(bm_sr) and not _present(results_dict.get("best_model_course_eligible_starts")):
            lines.append(f"  Legacy success rate {bm_sr:.0%} (eligibility unrecorded)")
    lines.extend(_course_lines(results_dict))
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


def _panel_label(result: dict[str, Any]) -> str:
    passed = result.get("publication_gate_passed", result.get("gate_passed"))
    return panel_label(result.get("gate_kind"), parse_optional_bool(passed))


def _gate_lines(results_dict: dict[str, Any]) -> list[str]:
    verdict = _panel_label(results_dict)
    if verdict == "unjudged":
        return []
    lines = ["Curriculum Gate", "-" * 40]
    lines.append("  Pilot (no pass criteria)" if verdict == "Pilot" else f"  Verdict:      {verdict}")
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


def _stage_row(run: Path, result: dict[str, Any]) -> str:
    stage = _stage_reference(result["stage"])
    verdict = _panel_label(result)
    directory = StageLayout(find_stage_dir(run, stage)).evaluation
    details = (directory / name for name in ("stage_summary.txt", "gate_verdict.json"))
    link = next((path.relative_to(run).as_posix() for path in details if path.is_file()), "—")
    cells = [
        f"Stage {stage}: {stage_display_name(stage, result['name'])}",
        verdict,
        _selected_reward(result),
        _final_reward(result),
        _final_length(result),
        link,
    ]
    notes = _course_lines(result)
    if verdict == "FAIL" and (failures := result.get("gate_failures")):
        notes.insert(0, " ".join(failures[0].split()))
    if notes:
        cells.append(" · ".join(notes))
    return " | ".join(cells)


def write_training_summary(
    run_dir,
    stage_results_list: list[dict[str, Any]],
    model_id: ModelId,
    algorithm: str,
    seed: int,
    n_envs: int,
    quick_test: bool = False,
) -> Path:
    """Show one row per stage, leaving full panel evidence in the stage directory."""
    run = Path(run_dir)
    summary_path = run / "training_summary.txt"
    total_duration = sum(r["duration_seconds"] for r in stage_results_list)
    lines = [
        "Mesozoic Labs Training Summary",
        f"Model:          {model_display_name(model_id)}",
        f"{algorithm} · seed {seed} · {n_envs} parallel envs · quick test {quick_test} · {datetime.now():%Y-%m-%d %H:%M:%S}",
        f"Run directory:  {run}",
        "",
        "Episode means +/- population SD. A panel pass alone does not certify a model.",
        "Stage | Panel | Selected reward | Final reward | Final length | Details | First failure or course notes",
        *(_stage_row(run, result) for result in stage_results_list),
        "",
        f"Total training time: {format_duration(total_duration)}",
    ]
    atomic_write_text(summary_path, "\n".join(lines) + "\n")
    return summary_path
