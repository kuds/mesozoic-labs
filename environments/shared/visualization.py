"""Training visualization utilities.

Produces diagnostic graphs from training artifacts (``evaluations.npz``
and ``diagnostics.npz``).  Originally defined inline in the Colab
training notebook, now shared so the notebook and
``reporting.generate_stage_artifacts`` generate consistent graphs.

All functions use ``matplotlib.pyplot`` via the ``Agg`` backend when
called headless (no display).  The notebook can continue to call
``plt.show()`` after each function returns.
"""

from __future__ import annotations

import logging
import math
import zlib
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from .direction_commands import stand_weights_of
from .model_id import ModelId
from .run_layout import RunLayout, StageLayout, stage_file
from .species_names import model_display_name
from .stage_manifest import StageManifestError, stage_display_name, stage_label
from .training_diagnostics import termination_fraction_keys as termination_fraction_keys

logger = logging.getLogger(__name__)

# Type alias for the (stage_ref, stage_dir) tuples used throughout: a stage
# reference is a legacy number (1-3) or a semantic stage id ("recover").
StageDirs = Sequence[tuple[int | str, str | Path]]


def _stage_style_index(stage_ref: "int | str", model_id: ModelId | None = None) -> int:
    """Stable small int for a stage reference, driving color/linestyle picks.

    Integer stages pass through unchanged so stages 1-3 keep their exact
    historical colors and linestyles.  A semantic id uses its manifest
    position when the model's stage manifest resolves it; otherwise a crc32
    fallback — NOT ``hash()``, which varies per process — keeps the style
    deterministic across runs.  Regression (F9): ``"recover" % 10`` raised
    TypeError inside stage_artifacts' broad try/except, silently costing
    recover runs every diagnostics figure.
    """
    if isinstance(stage_ref, int):
        return stage_ref
    if model_id is not None:
        from environments.shared.stage_manifest import StageManifestError, load_stage_manifest

        try:
            return load_stage_manifest(model_id).by_id(stage_ref).position
        except StageManifestError:
            pass
    return zlib.crc32(str(stage_ref).encode("utf-8")) % 1000


def _safe_legend(ax, **kwargs) -> None:
    """Call ``ax.legend()`` only when there are labeled artists, avoiding matplotlib warnings."""
    handles, labels = ax.get_legend_handles_labels()
    if labels:
        ax.legend(**kwargs)


def _has_finite(diag, key: str) -> bool:
    """Return True if *diag* holds *key* with at least one finite value.

    Presence is not evidence: DiagnosticsCallback saves EVERY info key for
    every species, so a key the environment never emits is an all-NaN series
    (a biped's rr/rl_foot_contact, allosaurus's heading_alignment). Keying a
    layout off ``key in diag`` rendered an empty "diagonal pair" panel for
    bipeds (narrow-tolerance postmortem, item 6).
    """
    import numpy as np

    if key not in diag:
        return False
    arr = np.asarray(diag[key], dtype=float)
    return arr.size > 0 and bool(np.isfinite(arr).any())


def _smooth(values, window: int = 50):
    """Apply a rolling-mean smoothing filter to *values*.

    Uses ``numpy.convolve`` with a uniform kernel.  Returns the original
    array unmodified when it has fewer points than *window*.
    """
    import numpy as np

    values = np.asarray(values, dtype=float)
    if len(values) < window:
        return values
    kernel = np.ones(window) / window
    # 'same' keeps the output length equal to the input length
    smoothed = np.convolve(values, kernel, mode="same")
    # Fix edge effects: at the borders the convolution averages over
    # fewer elements, so we leave the raw values for the first/last
    # half-window points.
    hw = window // 2
    smoothed[:hw] = values[:hw]
    smoothed[-hw:] = values[-hw:]
    return smoothed


def plot_training_curves(
    stage_dirs: StageDirs,
    stage_configs: dict[int | str, dict[str, Any]],
    model_id: ModelId,
    algorithm: str,
    save_path: "str | Path | None" = None,
    show: bool = True,
) -> "Any":
    """Show in-training evaluation panels and separate training rollout trends.

    Treat episode length and survival as separate measures. A final-step
    termination can contribute the full length without surviving the episode.
    """
    import matplotlib.pyplot as plt
    import numpy as np

    from .config import read_recorded_stage_config
    from .evaluation_history import recorded_mean_std, recorded_survival
    from .training_diagnostics import recorded_timing

    fig, panels = plt.subplot_mosaic(
        [["reward", "length"], ["survival", "survival"], ["tilt", "velocity"]],
        figsize=(14, 12),
    )
    survival = panels["survival"]
    missing: list[str] = []
    try:
        model_title = model_display_name(model_id)

        for index, (stage_num, stage_dir) in enumerate(stage_dirs):
            stage_dir = Path(stage_dir)
            config = stage_configs[stage_num]
            color = f"C{index % 10}"
            label = f"Stage {stage_num}: {stage_display_name(stage_num, config['name'])}"

            # Training rollouts have their own clock and can precede the first evaluation.
            diag_log = stage_file(stage_dir, "diagnostics.npz")
            if diag_log.exists():
                with np.load(diag_log) as diag:
                    if "timesteps" in diag and _has_finite(diag, "tilt_angle"):
                        panels["tilt"].plot(
                            diag["timesteps"], np.degrees(diag["tilt_angle"]), ".-", label=label, color=color
                        )
                    if "timesteps" in diag and _has_finite(diag, "forward_vel"):
                        live = _command_reference(stage_dir, config, diag)
                        reference = "requested heading" if live else "spawn heading"
                        panels["velocity"].plot(
                            diag["timesteps"], diag["forward_vel"], ".-", label=f"{label} · {reference}", color=color
                        )

            eval_log = stage_file(stage_dir, "evaluations.npz")
            if not eval_log.exists():
                missing.append(f"{label} · unavailable (no evaluations recorded)")
                continue
            with np.load(eval_log) as data:
                timesteps = np.asarray(data.get("timesteps"))
                results = np.asarray(data.get("results"))
                if results.ndim != 2 or not results.size or timesteps.shape != (len(results),):
                    missing.append(f"{label} · unavailable (missing or misaligned evaluation data)")
                    continue
                ep_lengths = np.asarray(data.get("ep_lengths"))
                horizon, dt = recorded_timing(stage_dir, evals=data)
                masks = recorded_survival(data, horizon)

            record = read_recorded_stage_config(stage_dir) or {}
            cur = _mapping(record.get("curriculum", config.get("curriculum_kwargs", {})))
            for key, samples, threshold in (
                ("reward", results, "min_avg_reward"),
                ("length", ep_lengths, "min_avg_episode_length"),
            ):
                if samples.shape != results.shape or samples.dtype.kind not in "iuf":
                    continue
                mean, std = recorded_mean_std(samples)
                panels[key].plot(timesteps, mean, ".-", color=color, label=label)
                panels[key].fill_between(timesteps, mean - std, mean + std, alpha=0.2, color=color)
                if (limit := cur.get(threshold)) is not None:
                    panels[key].axhline(limit, color=color, linestyle="--", alpha=0.5)

            fractions = [sum(mask) / len(mask) if mask else np.nan for mask in masks]
            measured = int(np.isfinite(fractions).sum())
            if measured:
                duration = f"{horizon} steps" + (f" ({horizon * dt:g} s)" if horizon and dt else "")
                survival.plot(
                    timesteps,
                    fractions,
                    ".-",
                    color=color,
                    label=f"{label} · {duration} · {results.shape[1]} episodes per evaluation",
                )
            if measured < len(masks):
                reason = "missing or conflicting horizon" if horizon is None else "incomplete lengths or end causes"
                missing.append(f"{label} · {len(masks) - measured} unavailable ({reason})")
            required = cur.get("min_full_horizon_fraction")
            if required is not None:
                survival.axhline(required, color=color, linestyle=":", label=f"{label} · minimum {required:.1%}")

        fig.suptitle(f"{model_title} {algorithm} – Training curves")
        panels["reward"].set(title="Evaluation return", ylabel="Mean return ± SD")
        panels["length"].set(title="Evaluation length", ylabel="Mean episode length ± SD (steps)")
        survival.set(
            title="In-training survival · reached the horizon without termination",
            ylabel="Fraction of evaluation episodes",
            ylim=(-0.05, 1.05),
        )
        if missing or not survival.lines:
            survival.text(
                0.5,
                0.5,
                "\n".join(missing) or "Survival unavailable · no evaluations recorded",
                ha="center",
                va="center",
                transform=survival.transAxes,
                fontsize=9,
            )
        panels["tilt"].set(title="Training rollouts", ylabel="Mean tilt angle (degrees)")
        panels["velocity"].set(title="Training rollouts", ylabel="Mean projected velocity (m/s)")
        for axis in panels.values():
            if not axis.lines and not axis.texts:
                axis.text(0.5, 0.5, "No data recorded", ha="center", va="center", transform=axis.transAxes)
            axis.set_xlabel("Training timesteps")
            axis.grid(True, alpha=0.3)
            _safe_legend(axis, fontsize=8)
        fig.tight_layout()

        if save_path is not None:
            fig.savefig(save_path, dpi=150, bbox_inches="tight")
            logger.info("Training curves saved to: %s", save_path)
    except BaseException:
        plt.close(fig)
        raise
    if not show:
        plt.close(fig)

    return fig


#: Mapping from diagnostic reward key -> config weight parameter name(s).  A signal "matters" to a stage if any
#: of its config weights is non-zero (``plot_diagnostics_graphs``' reward decomposition).  A reward key added to
#: ``DiagnosticsCallback.REWARD_KEYS`` gets its entry here in the same change.
_REWARD_KEY_TO_CONFIG_WEIGHTS: dict[str, tuple[str, ...]] = {
    "reward_forward": ("forward_vel_weight",),
    "reward_backward": ("backward_vel_penalty_weight",),
    "reward_drift": ("drift_penalty_weight",),
    "reward_alive": ("alive_bonus",),
    "reward_termination": ("fall_penalty",),
    "reward_energy": ("energy_penalty_weight",),
    "reward_tail": ("tail_stability_weight",),
    "reward_gait": ("gait_symmetry_weight", "gait_stability_weight"),
    "reward_posture": ("posture_weight",),
    "reward_nosedive": ("nosedive_weight",),
    "reward_height": ("height_weight",),
    "reward_bilateral_support": ("bilateral_support_weight",),
    "reward_foot_load_balance": ("foot_load_balance_weight",),
    "reward_leg_home_pose": ("leg_home_pose_weight",),
    "reward_head_clearance": ("head_clearance_weight",),
    "reward_neck_posture": ("neck_posture_weight",),
    "reward_tail_home_pose": ("tail_home_pose_weight",),
    "reward_neck_home_pose": ("neck_home_pose_weight",),
    "reward_foot_flatness": ("foot_flatness_weight",),
    "reward_stance_width": ("stance_width_weight",),
    "reward_floor_impact": ("floor_impact_weight",),
    "reward_airborne_substeps": ("airborne_substep_weight",),
    "reward_action_saturation": ("action_saturation_weight",),
    "reward_action_jerk": ("action_jerk_weight",),
    "reward_lateral_lean": ("lateral_lean_weight",),
    "reward_stance_stagger": ("stance_stagger_weight",),
    "reward_stance_cop_band": ("stance_cop_band_weight",),
    "reward_support_geom_coverage": ("support_geom_coverage_weight",),
    "reward_smoothness": ("smoothness_weight",),
    "reward_heading": ("heading_weight",),
    "reward_lateral": ("lateral_penalty_weight",),
    "reward_spin": ("spin_penalty_weight",),
    "reward_idle": ("idle_penalty_weight",),
}
#: The live command's tracking term (decision D-D60): ``DiagnosticsCallback`` records it as one of its
#: ``COMMAND_TRACKING_KEYS``, only from a run whose env emitted it, and its weight is the command config's
#: ``tracking_weight``, not an ``[env]`` kwarg.  The reward decomposition draws it after every other term.
_TRACKING_REWARD_KEY = "reward_tracking"
#: The tracking term's own colour and line width in the reward decomposition.  Every other term takes a tab10
#: colour by its index, and those wrap every ten terms, so the tracking term's index would share one with an active
#: locomote-stage term (``reward_tail``, ``reward_height``, ``reward_stance_width``) at the same per-stage line style;
#: black is no tab10 colour; the heavier line marks the locomote stage's dominant term apart from those it outweighs.
_TRACKING_REWARD_COLOR = "black"
_TRACKING_REWARD_LINEWIDTH = 2.5


def _tracking_weight(command_config: Any) -> float:
    """The command config's ``tracking_weight`` (a loaded config or its record); 0 without a live command."""
    if command_config is None:
        return 0.0
    value = (
        command_config.get("tracking_weight")
        if isinstance(command_config, Mapping)
        else getattr(command_config, "tracking_weight", None)
    )
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        return 0.0
    return float(value)


def _command_reference(stage_dir: str | Path, stage_config: Mapping[str, Any], diag: Mapping[str, Any]) -> bool:
    """Whether managed training measures progress relative to the active request.

    Prefer the recorded task over a supplied configuration, which can
    describe the current checkout. Earlier recordings lack a fingerprint.
    """
    from .config import read_recorded_stage_config
    from .training_diagnostics import command_reference

    recorded = command_reference(read_recorded_stage_config(stage_dir) or {}, diag)
    if recorded is not None:
        return recorded
    mode = stage_config.get("env_kwargs", {}).get("command_mode")
    return isinstance(mode, str) and mode != "none"


def plot_diagnostics_graphs(
    stage_dirs: StageDirs,
    stage_configs: dict[int | str, dict[str, Any]],
    model_id: ModelId,
    algorithm: str,
    save_dir: "str | Path | None" = None,
    show: bool = True,
) -> "tuple":
    """Create two diagnostic figures tracking advanced training metrics.

    Figure 1 -- Locomotion Health (``locomotion_health.png``):
      - Termination Breakdown, root height above local ground,
        Reward Decomposition across the bottom row

    Figure 2 -- Behavioral Metrics (``behavioral_metrics.png``):
      - Mean episode XY path to date across the top row, heading alignment
        and XY displacement from reset and from the active request's origin
        below it.  A panel no stage recorded (allosaurus emits no
        heading alignment) reads "No data recorded" instead of drawing
        blank.  The hunt's prey-distance and strike-success row left
        with it (decision D-D59).

    Neither figure draws a cost of transport or a gait symmetry:
    ``diagnostics.npz`` holds rollout means of the action penalty
    (``reward_energy``) and of each foot's contact force, which
    measure neither (an in-phase hop and an alternating walk give
    equal left and right means).

    Returns ``(fig1, fig2)``.  When *show* is ``False``, figures are
    closed after saving (headless usage, e.g. ``generate_stage_artifacts``).
    """
    import matplotlib.pyplot as plt
    import numpy as np

    from environments.shared.diagnostics import DiagnosticsCallback
    from environments.shared.training_diagnostics import root_height_label, termination_mix

    model_title = model_display_name(model_id)
    # The live command's tracking term last, so every other term keeps its colour on a command-free stage, whose
    # diagnostics.npz holds no reward_tracking series.
    _REWARD_COMPONENTS = [k for k in DiagnosticsCallback.REWARD_KEYS if k != "reward_total"] + [_TRACKING_REWARD_KEY]

    def _signal_active(reward_key: str, stage_num: "int | str", values: np.ndarray) -> bool:
        """Show configured terms and recorded contributions from implicit weights.

        A live stage's stand block counts (decision D-D62): a term its ``[env]``
        leaves at 0 is paid on the stand episodes when the block names its weight.
        The tracking term is active on a live stage whose command config's
        ``tracking_weight`` is above 0.
        """
        finite = np.isfinite(values)
        if not finite.any():
            return False
        env_kw = stage_configs.get(stage_num, {}).get("env_kwargs", {})
        if reward_key == _TRACKING_REWARD_KEY:
            live = str(env_kw.get("command_mode", "none")) != "none"
            return live and _tracking_weight(env_kw.get("command_config")) > 0.0
        weight_keys = _REWARD_KEY_TO_CONFIG_WEIGHTS.get(reward_key, ())
        stand = stand_weights_of(env_kw.get("command_config"))
        if not any(wk in env_kw or wk in stand for wk in weight_keys):
            # A missing weight can mean a constructor default or a fixed
            # contribution, such as Allosaurus posture. Trust the recording.
            return bool(np.any(values[finite] != 0))
        return any(abs(env_kw.get(wk, 0.0)) > 0 or abs(stand.get(wk, 0.0)) > 0 for wk in weight_keys)

    # -----------------------------------------------------------
    # Figure 1: Locomotion Health Metrics (the reward decomposition,
    # the densest panel, takes the whole bottom row)
    # -----------------------------------------------------------
    fig1, axes1 = plt.subplot_mosaic(
        [["termination", "pelvis_height"], ["rewards", "rewards"]],
        figsize=(14, 10),
    )
    try:
        fig1.suptitle(
            f"{model_title} {algorithm} \u2013 Locomotion Health",
            fontsize=14,
            fontweight="bold",
        )
        # Use the same palette for reward contributions and the per-stage traces.
        palette = plt.get_cmap("tab10")
        _reward_colors = [palette(i) for i in range(palette.N)]
        _all_term_data: dict = {}

        for stage_num, stage_dir in stage_dirs:
            stage_dir = Path(stage_dir)
            diag_log = stage_file(stage_dir, "diagnostics.npz")
            if not diag_log.exists():
                continue
            with np.load(diag_log) as diag:
                label = f"Stage {stage_num}: {stage_display_name(stage_num, stage_configs[stage_num]['name'])}"
                ts = np.asarray(diag["timesteps"]) if "timesteps" in diag else None
                if ts is None or len(ts) == 0:
                    continue
                style_idx = _stage_style_index(stage_num, model_id)
                color = _reward_colors[style_idx % 10]

                # Termination breakdown, collected per stage
                mix = termination_mix(diag)
                _all_term_data[f"{label}\n{mix.label}"] = mix.shares

                if _has_finite(diag, "pelvis_height"):
                    axes1["pelvis_height"].plot(ts, diag["pelvis_height"], ".-", label=label, color=color)

                # Reward Decomposition
                for _ci, _rkey in enumerate(_REWARD_COMPONENTS):
                    if _rkey not in diag:
                        continue
                    series = diag[_rkey]
                    if _signal_active(_rkey, stage_num, series):
                        # Only a live stage draws the tracking term, so a command-free stage's lines are unchanged.
                        _tracking = _rkey == _TRACKING_REWARD_KEY
                        _line_style: dict[str, Any] = {"linewidth": _TRACKING_REWARD_LINEWIDTH} if _tracking else {}
                        axes1["rewards"].plot(
                            ts,
                            _smooth(series),
                            label=f"S{stage_num} {_rkey.replace('reward_', '')}",
                            color=_TRACKING_REWARD_COLOR if _tracking else _reward_colors[_ci % len(_reward_colors)],
                            linestyle=["-", "--", "-."][style_idx % 3],
                            **_line_style,
                        )

        # Render termination breakdown as grouped bar chart
        _ax_term = axes1["termination"]
        if _all_term_data:
            _all_reasons = sorted({r for d in _all_term_data.values() for r in d})
            _x = np.arange(len(_all_term_data))
            _w = 0.8 / max(len(_all_reasons), 1)
            for _ri, _reason in enumerate(_all_reasons):
                _vals = [row.get(_reason, 0.0) if row else np.nan for row in _all_term_data.values()]
                _offset = (_ri - len(_all_reasons) / 2 + 0.5) * _w
                _ax_term.bar(_x + _offset, _vals, _w, label=_reason)
            _ax_term.set_xticks(_x)
            _ax_term.set_xticklabels(
                list(_all_term_data.keys()),
                rotation=15,
                ha="right",
                fontsize=8,
            )
            _safe_legend(_ax_term, fontsize=7, loc="upper right")
        else:
            _ax_term.text(
                0.5,
                0.5,
                "No termination data yet",
                transform=_ax_term.transAxes,
                ha="center",
                va="center",
                fontsize=12,
                color="gray",
            )
        _ax_term.set_title(f"{model_title} {algorithm} \u2013 Termination Breakdown")
        _ax_term.set_ylabel("Share of recorded terminal events")
        _ax_term.set_ylim(0.0, 1.05)
        _ax_term.grid(True, alpha=0.3)

        axes1["pelvis_height"].set_xlabel("Timesteps")
        height = root_height_label(model_id).title()
        axes1["pelvis_height"].set_ylabel(f"Mean {height.lower()} above local ground (m)")
        axes1["pelvis_height"].set_title(f"{model_title} {algorithm} \u2013 {height}")
        _safe_legend(axes1["pelvis_height"])
        axes1["pelvis_height"].grid(True, alpha=0.3)

        axes1["rewards"].set_xlabel("Timesteps")
        axes1["rewards"].set_ylabel("Mean Reward Component")
        axes1["rewards"].set_title(f"{model_title} {algorithm} \u2013 Reward Decomposition")
        _safe_legend(axes1["rewards"], fontsize=7, loc="upper left")
        axes1["rewards"].grid(True, alpha=0.3)

        fig1.tight_layout()
        if save_dir is not None:
            _p1 = Path(save_dir) / "locomotion_health.png"
            fig1.savefig(_p1, dpi=150, bbox_inches="tight")
            logger.info("Locomotion health graph saved to: %s", _p1)
    except BaseException:
        plt.close(fig1)
        raise
    if not show:
        plt.close(fig1)

    # -----------------------------------------------------------
    # Figure 2: Behavioral Metrics (distance traveled, which every
    # species records, across the top row, then one row of two panels)
    # -----------------------------------------------------------
    fig2, axes2 = plt.subplot_mosaic(
        [["distance", "distance"], ["heading", "drift"]],
        figsize=(14, 10),
    )
    try:
        fig2.suptitle(
            f"{model_title} {algorithm} \u2013 Behavioral Metrics",
            fontsize=14,
            fontweight="bold",
        )

        for stage_num, stage_dir in stage_dirs:
            stage_dir = Path(stage_dir)
            diag_log = stage_file(stage_dir, "diagnostics.npz")
            if not diag_log.exists():
                continue
            with np.load(diag_log) as diag:
                label = f"Stage {stage_num}: {stage_display_name(stage_num, stage_configs[stage_num]['name'])}"
                ts = np.asarray(diag["timesteps"]) if "timesteps" in diag else None
                if ts is None or len(ts) == 0:
                    continue
                color = palette(_stage_style_index(stage_num, model_id) % 10)

                live = _command_reference(stage_dir, stage_configs[stage_num], diag)
                reference = "requested heading" if live else "reset heading"
                if _has_finite(diag, "heading_alignment"):
                    ha = diag["heading_alignment"]
                    axes2["heading"].plot(ts, ha, label=f"{label} · {reference}", color=color)
                    if _has_finite(diag, "heading_alignment_std"):
                        ha_std = diag["heading_alignment_std"]
                        axes2["heading"].fill_between(
                            ts,
                            ha - ha_std,
                            ha + ha_std,
                            alpha=0.2,
                            color=color,
                        )

                # Diagnostics average all sampled control steps, including
                # unfinished episodes. These are never end-of-episode totals.
                if _has_finite(diag, "distance_traveled"):
                    axes2["distance"].plot(ts, diag["distance_traveled"], label=label, color=color)
                from_reset = _has_finite(diag, "xy_displacement_m")
                if from_reset:
                    axes2["drift"].plot(ts, diag["xy_displacement_m"], label=f"{label} · from reset", color=color)
                if (live or not from_reset) and _has_finite(diag, "drift_distance"):
                    origin = "command event start" if live else "reset"
                    axes2["drift"].plot(
                        ts,
                        diag["drift_distance"],
                        label=f"{label} · from {origin}",
                        color=color,
                        linestyle="--" if live else "-",
                    )

        axes2["heading"].set_xlabel("Timesteps")
        axes2["heading"].set_ylabel("Rollout mean cos θ (band ±1 SD)")
        axes2["heading"].set_title(f"{model_title} {algorithm} \u2013 Heading Alignment")
        _safe_legend(axes2["heading"])
        axes2["heading"].grid(True, alpha=0.3)

        axes2["distance"].set_xlabel("Timesteps")
        axes2["distance"].set_ylabel("Mean over rollout steps (m)")
        axes2["distance"].set_title(f"{model_title} {algorithm} \u2013 Episode XY path to date")
        _safe_legend(axes2["distance"])
        axes2["distance"].grid(True, alpha=0.3)

        axes2["drift"].set_xlabel("Timesteps")
        axes2["drift"].set_ylabel("Mean over rollout steps (m)")
        axes2["drift"].set_title(f"{model_title} {algorithm} \u2013 XY displacement")
        _safe_legend(axes2["drift"])
        axes2["drift"].grid(True, alpha=0.3)

        for _ax in axes2.values():
            if not _ax.get_lines():
                _ax.text(
                    0.5,
                    0.5,
                    "No data recorded",
                    transform=_ax.transAxes,
                    ha="center",
                    va="center",
                    fontsize=12,
                    color="gray",
                )

        fig2.tight_layout()
        if save_dir is not None:
            _p2 = Path(save_dir) / "behavioral_metrics.png"
            fig2.savefig(_p2, dpi=150, bbox_inches="tight")
            logger.info("Behavioral metrics graph saved to: %s", _p2)
    except BaseException:
        plt.close(fig2)
        if show:
            plt.close(fig1)
        raise
    if not show:
        plt.close(fig2)

    return fig1, fig2


def _touch_rule(diag: Any, *, reward: bool) -> str:
    """Describe the recorded minimum-force rule, keeping distinct regimes separate."""
    import numpy as np

    from .stance_diagnostics import touch_rule_label

    threshold = "touch_reward_threshold_n" if reward else "standard_touch_threshold_n"
    if not (_has_finite(diag, threshold) and _has_finite(diag, "touch_min_window_s")):
        return "threshold or window unknown"
    force, window = diag[threshold], diag["touch_min_window_s"]
    if any(not np.isclose(np.nanmin(x), np.nanmax(x)) for x in (force, window)):
        return "threshold or window varies"
    return touch_rule_label(
        float(np.nanmin(force)),
        float(np.nanmin(window)),
        reward=reward,
        summed=_has_finite(diag, "touch_reward_sum_feet_n"),
        maximum=_has_finite(diag, "touch_reward_max_foot_n"),
    )


def plot_foot_contacts(
    stage_dirs: StageDirs,
    stage_configs: dict[int | str, dict[str, Any]],
    model_id: ModelId,
    algorithm: str,
    save_path: "str | Path | None" = None,
    show: bool = True,
) -> "Any":
    """Plot rollout means of per-foot touch minima and synchronous diagonal overlap.

    A pair overlaps when both minima exceed the recorded threshold in
    the same control interval. Rollout means alone carry no timing evidence.
    """
    import matplotlib.pyplot as plt
    import numpy as np

    from .stance_diagnostics import DIAGONAL_PAIRS

    model_title = model_display_name(model_id)

    # Detect whether any stage has quadrupedal data (an all-NaN rr/rl series
    # would also route a biped's R/L lines through the four-foot branch
    # under FR/FL labels)
    is_quadruped = False
    for _, stage_dir in stage_dirs:
        diag_log = stage_file(stage_dir, "diagnostics.npz")
        if diag_log.exists():
            with np.load(diag_log) as diag:
                if _has_finite(diag, "rr_foot_contact") or _has_finite(diag, "rl_foot_contact"):
                    is_quadruped = True
                    break

    if is_quadruped:
        fig, axes = plt.subplots(2, 1, figsize=(14, 10))
        ax_feet = axes[0]
        ax_diag = axes[1]
    else:
        fig, ax_feet = plt.subplots(1, 1, figsize=(14, 5))
        ax_diag = None

    try:
        for stage_num, stage_dir in stage_dirs:
            stage_dir = Path(stage_dir)
            diag_log = stage_file(stage_dir, "diagnostics.npz")
            if not diag_log.exists():
                continue
            with np.load(diag_log) as diag:
                ts = np.asarray(diag["timesteps"]) if "timesteps" in diag else None
                if ts is None or len(ts) == 0:
                    continue

                label_base = f"Stage {stage_num}: {stage_display_name(stage_num, stage_configs[stage_num]['name'])}"

                force_label = label_base
                if _has_finite(diag, "touch_min_window_s"):
                    windows = np.asarray(diag["touch_min_window_s"])
                    if np.isfinite(windows).all() and np.isclose(np.min(windows), np.max(windows)):
                        force_label += f" · {1000 * np.nanmin(windows):g} ms"
                feet = {"r": "FR", "l": "FL", "rr": "RR", "rl": "RL"} if is_quadruped else {"r": "Right", "l": "Left"}
                for index, (prefix, foot) in enumerate(feet.items()):
                    key = f"{prefix}_foot_contact"
                    if _has_finite(diag, key):
                        ax_feet.plot(ts, diag[key], ".-", label=f"{force_label} – {foot}", color=f"C{index}", alpha=0.8)

                if ax_diag is not None:
                    rule = _touch_rule(diag, reward=False)
                    for index, (front, rear) in enumerate(DIAGONAL_PAIRS):
                        key = f"standard_touch_{front}_{rear}_overlap_duty"
                        if not _has_finite(diag, key):
                            continue
                        ax_diag.plot(
                            ts,
                            diag[key],
                            ".-",
                            color=f"C{index}",
                            label=f"{label_base} – {front.upper()} and {rear.upper()} ({rule})",
                        )

        ax_feet.set_xlabel("Training timesteps")
        ax_feet.set_ylabel("Rollout mean of control-interval minima (N)")
        ax_feet.set_title(f"{model_title} {algorithm} – Per-foot touch force")
        if not ax_feet.lines:
            ax_feet.text(0.5, 0.5, "Touch force unavailable", ha="center", va="center", transform=ax_feet.transAxes)
        _safe_legend(ax_feet, fontsize=8)
        ax_feet.grid(True, alpha=0.3)

        if ax_diag is not None:
            ax_diag.set_xlabel("Training timesteps")
            ax_diag.set_ylabel("Fraction of measured control intervals")
            ax_diag.set_title(f"{model_title} {algorithm} – Simultaneous diagonal touch above threshold")
            ax_diag.set_ylim(-0.05, 1.05)
            if not ax_diag.lines:
                ax_diag.text(
                    0.5,
                    0.5,
                    "Overlap unavailable · no synchronized contact measurements recorded",
                    ha="center",
                    va="center",
                    transform=ax_diag.transAxes,
                )
            _safe_legend(ax_diag, fontsize=8)
            ax_diag.grid(True, alpha=0.3)

        fig.tight_layout()

        if save_path is not None:
            fig.savefig(save_path, dpi=150, bbox_inches="tight")
            logger.info("Foot contact plot saved to: %s", save_path)
    except BaseException:
        plt.close(fig)
        raise
    if not show:
        plt.close(fig)

    return fig


def plot_stance_diagnostics(
    stage_dirs: StageDirs,
    stage_configs: dict[int | str, dict[str, Any]],
    model_id: ModelId,
    algorithm: str,
    save_path: "str | Path | None" = None,
    show: bool = True,
) -> "Any":
    """Plot the stance signals a run actually recorded, including all four quadruped feet."""
    import matplotlib.pyplot as plt
    import numpy as np

    from .stance_diagnostics import GYRO_KEYS, TOUCH_DUTY_KEYS
    from .training_diagnostics import root_height_label

    feet = ("r", "l", "fr", "fl", "rr", "rl")
    touch_panels = (
        ("Touch support by side", (*TOUCH_DUTY_KEYS, "all_feet_support_duty")),
        ("Touch duty per foot", tuple(f"{foot}_foot_contact_duty" for foot in feet)),
        ("Touch load share per foot", tuple(f"{foot}_foot_load_share" for foot in feet)),
        ("Left/right load", ("foot_load_balance", "foot_load_imbalance")),
    )
    candidates = (
        *((title, (*keys, *(f"standard_touch_{key}" for key in keys))) for title, keys in touch_panels),
        ("Reward touch duty", tuple(f"touch_reward_{key}" for key in TOUCH_DUTY_KEYS)),
        ("Touchdown alternation", ("alternation_ratio",)),
        ("Leg home pose", ("leg_home_pose_error",)),
        ("Head height (m)", ("head_tip_z", "head_pelvis_rel_z")),
        ("Neck posture (rad)", ("neck_posture_error",)),
        ("Root height (m)", ("pelvis_height", "height_error")),
        ("Root tilt (rad)", ("tilt_angle",)),
        ("Drift (m)", ("drift_distance",)),
        ("Root gyro · local frame (rad/s)", GYRO_KEYS),
        ("Legacy angular velocity · source varies", ("pelvis_yaw_vel", "pelvis_angular_vel")),
    )
    legacy_touch = {key for _, keys in touch_panels for key in keys}
    labels = {
        **dict(zip(GYRO_KEYS, ("signed Z", "absolute Z", "norm"), strict=True)),
        "pelvis_height": f"{root_height_label(model_id)} above local ground (m)",
        "height_error": "absolute height error (m)",
        "tilt_angle": "tilt (rad)",
        "head_tip_z": "head tip clearance (m)",
        "head_pelvis_rel_z": "head elevation relative to pelvis (m)",
        "neck_posture_error": "neck RMS error (rad)",
        "leg_home_pose_error": "leg RMS error (rad)",
    }

    def recorded(diag: Any, key: str) -> bool:
        if key in legacy_touch and _has_finite(diag, f"standard_touch_{key}"):
            return False
        if key in ("pelvis_yaw_vel", "pelvis_angular_vel") and _has_finite(diag, "root_gyro_z_rad_s"):
            return False
        return _has_finite(diag, key)

    def series_label(diag: Any, key: str) -> str:
        if key in legacy_touch:
            return key.replace("_", " ") + " (legacy threshold unknown)"
        if not key.startswith(("standard_touch_", "touch_reward_")):
            return labels.get(key, key.replace("_", " "))
        reward = key.startswith("touch_reward_")
        prefix = "touch_reward_" if reward else "standard_touch_"
        field = key.removeprefix(prefix).replace("_", " ")
        return f"{field} ({_touch_rule(diag, reward=reward)})"

    available: set[str] = set()
    for _, stage_dir in stage_dirs:
        diag_path = stage_file(stage_dir, "diagnostics.npz")
        if diag_path.exists():
            with np.load(diag_path) as diag:
                if "timesteps" in diag and diag["timesteps"].size:
                    available.update(key for _, keys in candidates for key in keys if recorded(diag, key))
    # Older files with only generic pose, drift or a front pair have no reliable stance series.
    if not any(
        key.endswith(("_support_duty", "_foot_contact_duty", "_foot_load_share")) or key.endswith("unsupported_duty")
        for key in available
    ):
        return None

    panels = [(title, keys) for title, keys in candidates if available.intersection(keys)]
    columns = min(3, len(panels))
    rows = math.ceil(len(panels) / columns)
    fig, axes = plt.subplots(rows, columns, figsize=(6 * columns, 5 * rows), squeeze=False)
    for axis in axes.flat[len(panels) :]:
        axis.set_visible(False)
    try:
        fig.suptitle(
            f"{model_display_name(model_id)} {algorithm} – Stance Diagnostics",
            fontsize=14,
            fontweight="bold",
        )

        stage_labels: list[str] = []
        for stage_num, stage_dir in stage_dirs:
            diag_path = stage_file(stage_dir, "diagnostics.npz")
            if not diag_path.exists():
                continue
            with np.load(diag_path) as diag:
                if "timesteps" not in diag or len(diag["timesteps"]) == 0:
                    continue
                timesteps = diag["timesteps"]
                stage_name = stage_display_name(stage_num, stage_configs.get(stage_num, {}).get("name"))
                live = _command_reference(stage_dir, stage_configs.get(stage_num, {}), diag)
                labels["drift_distance"] = "from command event start" if live else "from spawn"
                for axis, (title, keys) in zip(axes.flat[: len(panels)], panels, strict=True):
                    for key in keys:
                        if not recorded(diag, key):
                            continue
                        axis.plot(
                            timesteps,
                            diag[key],
                            ".-",
                            label=f"S{stage_num} {series_label(diag, key)}",
                        )
                    axis.set_title(title)
                    axis.set_xlabel("Training timesteps · rollout means")
                    axis.grid(True, alpha=0.3)
                    _safe_legend(axis, fontsize=7)
                stage_labels.append(f"S{stage_num}: {stage_name}")
        if stage_labels:
            fig.text(0.99, 0.01, " | ".join(stage_labels), ha="right", fontsize=8)

        fig.tight_layout()
        if save_path is not None:
            fig.savefig(save_path, dpi=150, bbox_inches="tight")
            logger.info("Stance diagnostics plot saved to: %s", save_path)
    except BaseException:
        plt.close(fig)
        raise
    if not show:
        plt.close(fig)
    return fig


#: ``plot_gate_progress``'s panels, in order: a group is drawn when ``gate_progress.npz`` holds any of its keys.
GATE_PROGRESS_PANELS: tuple[str, ...] = ("reward", "cop", "over_bar", "screen", "balance", "leg_dc")
#: The advisories' over-bar thresholds drawn on the over-bar panel: PostureDrift's and PostureTrend's defaults.
_OVER_BAR_LINES: tuple[tuple[float, str], ...] = ((0.5, "PostureDrift 0.5"), (0.1, "PostureTrend 0.1"))


def _gate_progress_groups(keys: Sequence[str]) -> dict[str, list[str]]:
    """The ``gate_progress.npz`` keys of each of :data:`GATE_PROGRESS_PANELS`' groups (only those present)."""
    groups: dict[str, list[str]] = {
        "reward": [key for key in ("mean_reward", "full_horizon_fraction") if key in keys],
        "cop": [
            key
            for key in keys
            if key.endswith(("_sole_cop_fore_aft", "_foot_cop_fore_aft")) and not key.startswith("max_")
        ],
        "over_bar": [key for key in keys if key.endswith("_over_bar_fraction")],
        "screen": [key for key in ("screen_v2_clean_lcb",) if key in keys],
        "balance": [key for key in ("com_fore_aft_mean_m", "xcom_toe_margin_min_m") if key in keys],
        "leg_dc": [key for key in keys if key.startswith(("leg_dc_", "leg_q_"))],
    }
    if "mean_reward" not in groups["reward"]:
        groups["reward"] = []
    return {name: groups[name] for name in GATE_PROGRESS_PANELS if groups[name]}


def _records_a_live_command(stage_dir: "str | Path") -> bool:
    """Whether *stage_dir*'s recorded ``stage_config.json`` task has a command section (a live-command stage)."""
    from .config import read_recorded_stage_config

    record = read_recorded_stage_config(stage_dir) or {}
    fingerprint = record.get("task_fingerprint")
    return isinstance(fingerprint, dict) and isinstance(fingerprint.get("command"), dict)


def plot_gate_progress(
    stage_dir: "str | Path",
    *,
    curriculum_kwargs: "dict[str, Any] | None" = None,
    model_id: ModelId | None = None,
    save_path: "str | Path | None" = None,
    show: bool = False,
    live_command: bool | None = None,
) -> Any:
    """One figure of a stage's ``gate_progress.npz``: a panel per group it holds, against millions of steps.

    1. ``mean_reward``, with the run's zero-action (statue) reward when its
       ``zero_action_baseline.json`` covers the model and the stage runs no
       live command, and ``full_horizon_fraction`` on a twin axis (that
       baseline is the hold's statue, so on a live-command stage, whose
       *live_command* is true or, when ``None``, whose recorded
       ``stage_config.json`` task has a command section, it would compare
       the locomote stage with another task; decision D-D62);
    2. the signed per-foot pad and whole-foot centres of pressure
       (``<label>_sole_cop_fore_aft``, ``<label>_foot_cop_fore_aft``), with
       each declared bar at plus and minus;
    3. each rail's over-bar fraction, with PostureDrift's 0.5 and
       PostureTrend's 0.1 dashed;
    4. the in-training v2 screen's ``screen_v2_clean_lcb`` against the
       stage's ``min_clean_hold_lcb``;
    5. ``com_fore_aft_mean_m`` and ``xcom_toe_margin_min_m``, with 0;
    6. the leg DC, left-minus-right and mirror-even, commanded
       (``leg_dc_``, solid) and achieved (``leg_q_``, dashed).

    Returns the figure, or ``None`` when there is no file or no row.
    Report-only; reads the file and writes *save_path* only.
    """
    import matplotlib.pyplot as plt
    import numpy as np

    path = stage_file(stage_dir, "gate_progress.npz")
    if not path.is_file():
        return None
    with np.load(path) as data:
        series = {key: np.asarray(data[key], dtype=float) for key in data.files}
    timesteps = series.get("timesteps")
    if timesteps is None or not timesteps.size:
        return None
    steps = timesteps / 1e6
    rows = {key: values for key, values in series.items() if values.shape == timesteps.shape and key != "timesteps"}
    groups = _gate_progress_groups(tuple(rows))
    if not groups:
        return None
    curriculum = dict(curriculum_kwargs or {})

    def bar(key: str) -> float | None:
        value = curriculum.get(key)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(float(value)):
            return None
        return float(value)

    figure, axes = plt.subplots(len(groups), 1, figsize=(12, 3.2 * len(groups)), sharex=True, squeeze=False)
    try:
        title = model_display_name(model_id) if model_id is not None else Path(stage_dir).name
        figure.suptitle(f"{title} – gate progress ({Path(stage_dir).name})", fontsize=13, fontweight="bold")
        for axis, (name, keys) in zip(axes[:, 0], groups.items()):
            if name == "reward":
                axis.plot(steps, rows["mean_reward"], ".-", label="mean reward", color="C0")
                statue = None
                if live_command is None:
                    live_command = _records_a_live_command(stage_dir)
                if model_id is not None and not live_command:
                    from .curriculum.baseline_watch import read_zero_action_baseline

                    statue = read_zero_action_baseline(RunLayout.for_stage(stage_dir).run_dir, model_id)
                if statue is not None:
                    axis.axhline(statue, color="0.4", linestyle=":", label=f"zero action {statue:.0f}")
                axis.set_ylabel("reward")
                if "full_horizon_fraction" in rows:
                    twin = axis.twinx()
                    twin.plot(steps, rows["full_horizon_fraction"], ".-", color="C1", label="recorded full horizon")
                    limit = bar("min_full_horizon_fraction")
                    if limit is not None:
                        twin.axhline(limit, color="C1", linestyle=":", label=f"minimum {limit:.1%}")
                    twin.set_ylim(-0.05, 1.05)
                    twin.set_ylabel("full-horizon fraction")
                    _safe_legend(twin, loc="lower right", fontsize=8)
            elif name == "cop":
                for key in keys:
                    style = "-" if key.endswith("_sole_cop_fore_aft") else "--"
                    axis.plot(steps, rows[key], style, marker=".", label=key)
                for key, color in (("max_sole_cop_fore_aft", "C3"), ("max_foot_cop_fore_aft", "C4")):
                    limit = bar(key)
                    if limit is not None:
                        for sign in (1.0, -1.0):
                            axis.axhline(
                                sign * limit, color=color, linestyle=":", label=f"{key} bar" if sign > 0 else None
                            )
                axis.axhline(0.0, color="0.7", linewidth=0.8)
                axis.set_ylabel("signed CoP (half-lengths)")
            elif name == "over_bar":
                for key in keys:
                    axis.plot(steps, rows[key], ".-", label=key)
                for level, label in _OVER_BAR_LINES:
                    axis.axhline(level, color="0.5", linestyle="--", linewidth=0.8, label=label)
                axis.set_ylim(-0.05, 1.05)
                axis.set_ylabel("over-bar fraction")
            elif name == "screen":
                axis.plot(
                    steps, rows["screen_v2_clean_lcb"], ".-", label="screen clean LCB (yaw 0, no statue criteria)"
                )
                limit = bar("min_clean_hold_lcb")
                if limit is not None:
                    axis.axhline(limit, color="C3", linestyle=":", label=f"min_clean_hold_lcb {limit:.2f}")
                axis.set_ylim(-0.05, 1.05)
                axis.set_ylabel("clean LCB")
            elif name == "balance":
                for key in keys:
                    axis.plot(steps, rows[key], ".-", label=key)
                axis.axhline(0.0, color="0.5", linewidth=0.8)
                axis.set_ylabel("m")
            else:
                for key in keys:
                    axis.plot(steps, rows[key], "-" if key.startswith("leg_dc_") else "--", marker=".", label=key)
                axis.axhline(0.0, color="0.7", linewidth=0.8)
                axis.set_ylabel("degrees")
            axis.grid(alpha=0.3)
            _safe_legend(axis, loc="upper left", fontsize=7, ncol=2)
        axes[-1, 0].set_xlabel("steps (millions)")
        figure.tight_layout()
        if save_path is not None:
            figure.savefig(save_path, dpi=120, bbox_inches="tight")
            logger.info("Gate progress figure saved to: %s", save_path)
    except BaseException:
        plt.close(figure)
        raise
    if not show:
        plt.close(figure)
    return figure


#: The ``command_tracking/v1`` figures ``generate_stage_artifacts`` draws into ``figures/`` (decision D-D61).
COMMAND_TRACKING_FIGURE = "command_tracking.png"
COMMAND_GATE_PROGRESS_FIGURE = "command_gate_progress.png"
#: The tracking fraction over training: ``diagnostics.npz``'s rollout mean of the env's in-tolerance flag.
_TRACKING_HISTORY_KEY = "tracking_in_tolerance"
#: Per-episode tracking threshold. Walk excludes settling, Follow includes every step.
_TRACKING_BAR_KEYS: dict[str, str] = {"walk": "min_cruise_tracking_fraction", "follow": "min_follow_tracking_fraction"}


def _mapping(value: Any) -> dict[str, Any]:
    """*value* when it is a JSON object, else an empty one (the figures read recorded files leniently)."""
    return value if isinstance(value, dict) else {}


def _true_runs(times: Any, flags: Any) -> list[tuple[float, float]]:
    """The ``(start, end)`` time spans of the consecutive steps whose flag is set (each step ends at its time)."""
    spans: list[tuple[float, float]] = []
    start = None
    previous = 0.0
    for time_s, flag in zip(times, flags):
        if flag and start is None:
            start = previous
        if not flag and start is not None:
            spans.append((start, previous))
            start = None
        previous = float(time_s)
    if start is not None:
        spans.append((start, previous))
    return spans


def _command_tracking_history(stage_dir: Path) -> "tuple[Any, Any] | None":
    """``(timesteps, in-tolerance fraction)`` from the stage's ``diagnostics.npz``, or ``None`` when not recorded."""
    import numpy as np

    path = stage_file(stage_dir, "diagnostics.npz")
    if not path.is_file():
        return None
    with np.load(path) as data:
        if _TRACKING_HISTORY_KEY not in data.files or "timesteps" not in data.files:
            return None
        timesteps = np.asarray(data["timesteps"], dtype=float)
        fraction = np.asarray(data[_TRACKING_HISTORY_KEY], dtype=float)
    if fraction.shape != timesteps.shape or not np.isfinite(fraction).any():
        return None
    return timesteps, fraction


def _recorded_cruise_ramp(stage_dir: "str | Path") -> "tuple[float, int] | None":
    """The cruise ramp ``(start_fraction, timesteps)`` *stage_dir*'s recorded task declares; ``None`` without one."""
    from .config import read_recorded_stage_config

    record = read_recorded_stage_config(stage_dir) or {}
    fingerprint = record.get("task_fingerprint")
    command = fingerprint.get("command") if isinstance(fingerprint, dict) else None
    config = command.get("config") if isinstance(command, dict) else None
    if not isinstance(config, dict):
        return None
    start, timesteps = config.get("cruise_ramp_start_fraction"), config.get("cruise_ramp_timesteps")
    if isinstance(start, bool) or not isinstance(start, (int, float)):
        return None
    if isinstance(timesteps, bool) or not isinstance(timesteps, int) or timesteps <= 0:
        return None
    return float(start), int(timesteps)


def _recorded_same_stage_resumes(stage_dir: "str | Path") -> list[tuple[str, int | None]]:
    """The checkpoints *stage_dir*'s recorded run resumed its own stage from, oldest first.

    Each is its file name and, for a load that continued the run, the step
    count it resumed at; ``None`` for a load that restarted the step counter.
    ``save_stage_config`` records a root's resume as ``run.load_mode``
    ``"resume_same_stage"`` with its ``load_path``, and the resume of a stage
    that entered from its parent under ``run.resume_load_path``
    (:data:`~environments.shared.config.RESUME_LINEAGE_KEYS`);
    ``record_resume_session`` lists every session that continued the record
    under ``run.resume_sessions``.  As ``train_base.resume_checkpoint_steps``
    reads a load, only a PPO load of one of the stage's own periodic
    checkpoints (``<label>_<steps>_steps.zip``,
    ``policy_loading._PERIODIC_CHECKPOINT_RE``) continues the run: a SAC load
    (the recorded ``algorithm``; nothing persists its replay buffer) or a
    checkpoint whose name carries no step count (``best_model.zip``,
    ``<label>_final.zip``) restarts the counter and seeds nothing.  A record
    that names no algorithm or stage is not held to them.
    """
    from .config import RESUME_SESSIONS_KEY, read_recorded_stage_config
    from .policy_loading import _PERIODIC_CHECKPOINT_RE

    record = read_recorded_stage_config(stage_dir) or {}
    run = record.get("run")
    if not isinstance(run, dict):
        return []
    algorithm = record.get("algorithm")
    restarts = isinstance(algorithm, str) and algorithm.upper() != "PPO"
    try:
        label = stage_label(record["stage"]) if "stage" in record else None
    except StageManifestError:
        label = None
    paths = [run.get("load_path")] if run.get("load_mode") == "resume_same_stage" else []
    sessions = run.get(RESUME_SESSIONS_KEY)
    if isinstance(sessions, list):
        paths.extend(session.get("resume_load_path") for session in sessions if isinstance(session, dict))
    # The latest session's checkpoint; already listed when record_resume_session recorded that session.
    paths.append(run.get("resume_load_path"))
    resumes: list[tuple[str, int | None]] = []
    seen: set[str] = set()
    for path in paths:
        if not isinstance(path, str) or not path or path in seen:
            continue
        seen.add(path)
        name = Path(path).name
        stem = name[: -len(".zip")] if name.endswith(".zip") else name
        match = _PERIODIC_CHECKPOINT_RE.match(stem)
        continues = match is not None and not restarts and label in (None, match.group(1))
        resumes.append((name, int(match.group(2)) if continues and match is not None else None))
    return resumes


def plot_command_tracking(
    stage_dir: "str | Path",
    *,
    curriculum_kwargs: "dict[str, Any] | None" = None,
    model_id: ModelId | None = None,
    save_path: "str | Path | None" = None,
    show: bool = False,
) -> Any:
    """A ``command_tracking/v1`` stage's tracking: commanded against achieved over panel episodes, and over training.

    One column per chart episode of ``command_tracking_trace.csv``
    (``reporting.command_tracking_trace``: the panel's first episode whose
    reset drew a cruise command and its first that drew a stand), each with

    1. requested and achieved planar speed, with the signed component
       along the request for moving steps;
    2. commanded and achieved heading rate;
    3. instantaneous heading error on moving steps, or displacement
       from reset when every executed command was a stop.

    Each step ends at its timestamp. The tolerance bands and the green
    in-tolerance shading cover that same interval. Moving steps use the
    recorded tracking window for velocity, speed and yaw rate. Stops use
    instantaneous speed and yaw rate. The reset family only identifies
    the draw. Walk has a single command and its own settling markers.
    Follow evaluates tracking over the entire episode and judges event
    settlement separately.
    Only the trace rows rolled on the report's handoff checkpoint are drawn
    (``command_tracking_trace.trace_rows_of``): a trace of another pair, or
    a trace without a report, is left out.
    The bottom panel is the tracking fraction over training, the training
    rollouts' mean of the env's in-tolerance flag (``diagnostics.npz``'s
    ``tracking_in_tolerance``, all steps of a stochastic policy, both
    families), against the profile's per-episode tracking bar; "not
    recorded" when the file holds none.  The training rollouts run the
    cruise ramp's commanded speeds (decision D-D62), not the end state the
    panel and the bar are judged on, so when the recorded
    ``stage_config.json`` task declares a ramp its window is shaded: there a
    standing policy reads partly in tolerance at the ramp's slow commands,
    and a walker's fraction can fall as the commands rise.  The shading
    stops at the history's last rollout, so the axis follows the data on a
    run shorter than its ramp, and the label then says the ramp continues
    past the run.

    Returns the figure, or ``None`` when the stage has neither a trace nor a
    tracking history.  Report-only; reads the stage directory and writes
    *save_path* only.
    """
    import math
    import textwrap

    import matplotlib.pyplot as plt
    import numpy as np

    from .behavior_evaluation import settling_allowance_s
    from .curriculum.command_tracking_evidence import COMMAND_TRACKING_REPORT_JSON
    from .curriculum.command_tracking_gate import FOLLOW_PROFILE, SPEED_SETTLE_S, STAND_SETTLE_S, WALK_PROFILE
    from .direction_commands import tracking_limits
    from .file_io import read_json_object
    from .reporting.command_tracking_trace import (
        COMMAND_TRACKING_TRACE_CSV,
        read_command_tracking_trace,
        trace_episodes,
        trace_rows_of,
    )

    stage_dir = Path(stage_dir)
    layout = StageLayout(stage_dir)
    report = read_json_object(layout.file(COMMAND_TRACKING_REPORT_JSON)) or {}
    trace_path = layout.file(COMMAND_TRACKING_TRACE_CSV)
    trace = read_command_tracking_trace(trace_path) or []
    current = trace_rows_of(trace, report)
    if len(current) != len(trace):
        logger.warning(
            "%s: %d of %d trace rows were not rolled on the report's handoff checkpoint; they are not drawn",
            trace_path,
            len(trace) - len(current),
            len(trace),
        )
    episodes = trace_episodes(current)
    history = _command_tracking_history(stage_dir)
    if not episodes and history is None:
        return None
    measurement = _mapping(report.get("measurement"))
    tolerances = _mapping(measurement.get("tolerances"))
    yaw_rate_max = measurement.get("yaw_rate_max")
    window_s = measurement.get("tracking_window_s")
    if isinstance(window_s, bool) or not isinstance(window_s, (int, float)) or not math.isfinite(float(window_s)):
        window_s = 0.0
    curriculum = dict(curriculum_kwargs or {})
    curriculum.update(report.get("thresholds") or {})
    profile = report.get("profile") or curriculum.get("profile")
    evidence = {
        int(entry["record"]["seed"]): entry
        for entry in report.get("episode_evidence") or ()
        if isinstance(entry, dict)
        and isinstance(entry.get("record"), dict)
        and isinstance(entry["record"].get("seed"), int)
    }

    def tolerance(name: str) -> float:
        value = tolerances.get(name)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
            return math.nan
        return float(value)

    def band(axis: Any, edges: Any, low: Any, high: Any, label: str) -> None:
        if np.isfinite(low).any():
            axis.fill_between(edges, np.repeat(low, 2), np.repeat(high, 2), color="0.88", linewidth=0, label=label)

    def column(rows: Sequence[Any], key: str) -> Any:
        return np.asarray([float(row[key]) for row in rows], dtype=float)

    columns = max(1, len(episodes))
    panel_rows = 3 if episodes else 0
    figure = plt.figure(figsize=(7.0 * columns, 3.45 * panel_rows + 3.0))
    try:
        grid = figure.add_gridspec(panel_rows + 1, columns)
        title = f"{model_display_name(model_id)} – " if model_id is not None else ""
        figure.suptitle(f"{title}Command tracking ({stage_dir.name})", fontsize=13, fontweight="bold")
        for index, (seed, family, rows) in enumerate(episodes):
            times = column(rows, "time_s")
            commanded = column(rows, "desired_speed")
            flags = [bool(row["in_tolerance"]) for row in rows]
            moving = commanded > 0.0
            stopped = commanded == 0.0
            # Each request lasts from the preceding control boundary through
            # this step. Repeating the edges also preserves single-step spans.
            edges = np.repeat(np.r_[0.0, times], 2)[1:-1]
            axes = [figure.add_subplot(grid[row, index]) for row in range(3)]
            speed_axis, yaw_axis, third_axis = axes
            scored = bool(rows and "scored_desired_speed_mps" in rows[0])
            windowed = window_s > 0 and moving.any()
            band_label = "all tests in tolerance"
            if windowed:
                band_label += f" ({window_s:g} s trailing means while moving)"
            requested = commanded
            commanded_yaw = column(rows, "command_yaw_rate")
            yaw_target = np.where(stopped, 0.0, commanded_yaw)
            if scored:
                speed_limit = column(rows, "speed_tolerance_mps")
                yaw_limit = column(rows, "yaw_rate_tolerance_rad_s")
                if windowed:
                    requested = column(rows, "scored_desired_speed_mps")
                    yaw_target = np.where(stopped, 0.0, column(rows, "scored_command_yaw_rate_rad_s"))
            else:
                # Older traces omit the heading-frame velocity components.
                # Never pass off a raw speed band as a windowed comparison.
                limits = {
                    name: tolerance(name)
                    for name in (
                        "velocity_tolerance",
                        "yaw_rate_tolerance",
                        "stop_speed_tolerance",
                        "stop_yaw_rate_tolerance",
                    )
                }
                stop_speed, stop_yaw = tracking_limits(False, limits)
                move_speed, move_yaw = tracking_limits(True, limits)
                speed_limit = np.where(stopped, stop_speed, np.nan if windowed else move_speed)
                yaw_limit = np.where(stopped, stop_yaw, np.nan if windowed else move_yaw)
            low = np.where(stopped, 0.0, requested - speed_limit)
            band(speed_axis, edges, low, requested + speed_limit, "planar speed tolerance")
            band(yaw_axis, edges, yaw_target - yaw_limit, yaw_target + yaw_limit, "yaw-rate tolerance")
            for axis, target, raw, measured, color, label in (
                (speed_axis, commanded, "actual_speed", "scored_actual_speed_mps", "C0", "planar speed"),
                (yaw_axis, commanded_yaw, "actual_yaw_rate", "scored_actual_yaw_rate_rad_s", "C1", "yaw rate"),
            ):
                axis.plot(edges, np.repeat(target, 2), color="0.2", linestyle="--", label="request per step")
                axis.plot(
                    times, column(rows, raw), color=color, alpha=0.45 if windowed else 1.0, label=f"{label} per step"
                )
                if windowed and scored:
                    axis.plot(
                        times,
                        np.where(moving, column(rows, measured), np.nan),
                        color=color,
                        label=f"{label} scored over {window_s:g} s",
                    )
                elif windowed:
                    axis.text(
                        0.02, 0.03, "Windowed signals unavailable in this trace", transform=axis.transAxes, fontsize=8
                    )
            if moving.any():
                along = np.where(moving, column(rows, "speed_along_heading_mps"), np.nan)
                speed_axis.plot(times, along, color="C3", linewidth=0.8, label="along requested heading per step")
            if profile == WALK_PROFILE:
                window, metric = (SPEED_SETTLE_S, "speed ratio") if moving.any() else (STAND_SETTLE_S, "stand hold")
                speed_axis.axvline(window, color="0.5", linestyle=":", label=f"{metric} after {window:g} s")
            speed_axis.set_ylabel("speed (m/s)")
            yaw_axis.set_ylabel("yaw rate (rad/s)")

            entry = evidence.get(seed) or {}
            record = _mapping(entry.get("record"))
            if not moving.any():
                third_axis.plot(
                    times, column(rows, "course_progress_m"), color="C4", label="XY displacement from reset"
                )
                third_axis.set_ylabel("displacement (m)")
            else:
                bound = np.where(moving, math.degrees(tolerance("heading_tolerance")), np.nan)
                band(third_axis, edges, -bound, bound, "heading tolerance while moving")
                error = np.where(moving, np.degrees(column(rows, "heading_error_rad")), np.nan)
                third_axis.plot(times, error, color="C4", label="requested minus actual per step")
                initial = record.get("initial_heading_error_rad")
                if (
                    profile == WALK_PROFILE
                    and isinstance(initial, (int, float))
                    and isinstance(yaw_rate_max, (int, float))
                    and yaw_rate_max > 0
                ):
                    deadline = settling_allowance_s(initial, yaw_rate_max, window_s)
                    third_axis.axvline(deadline, color="0.5", linestyle=":", label=f"settle deadline {deadline:.2f} s")
                third_axis.axhline(0.0, color="0.7", linewidth=0.8)
                third_axis.set_ylabel("heading error (deg)")
            third_axis.set_xlabel("time since reset (s)")

            if "success" in entry:
                failed = sorted({str(reason).split(":", 1)[0] for reason in entry.get("reasons") or ()})
                shown = ", ".join(failed[:4]) + (f" and {len(failed) - 4} more" if len(failed) > 4 else "")
                verdict = "passed" if entry["success"] else (f"failed: {shown}" if shown else "failed")
                verdict = f"Panel episode {verdict}"
            else:
                verdict = "not in the report"
            matches = rows[0]["record_matches_report"] if rows else False
            provenance = "trace matches report" if matches else "re-rolled trace differs from report"
            commanded_label = f"{commanded[0]:.3g} m/s" if commanded.size else "n/a"
            speed_axis.set_title(
                f"Seed {seed} · {family} reset · initially commanded {commanded_label} ({provenance})\n"
                + textwrap.fill(verdict, width=90),
                fontsize=9,
            )
            for axis in axes:
                # Over the tolerance bands, so the steps the gate's in-tolerance test holds stay visible.
                for number, (start, end) in enumerate(_true_runs(times, flags)):
                    axis.axvspan(
                        start, end, color="C2", alpha=0.15, linewidth=0, label=band_label if number == 0 else None
                    )
                axis.grid(alpha=0.3)
                # A late Follow switch is often the most informative
                # part of the trace. Keep the legend outside the data.
                offset = -0.27 if axis is third_axis else -0.16
                _safe_legend(axis, loc="upper center", bbox_to_anchor=(0.5, offset), ncol=2, fontsize=7)

        training = figure.add_subplot(grid[panel_rows, :])
        if history is not None:
            timesteps, fraction = history
            training.plot(timesteps / 1e6, fraction, color="C0", label="in-tolerance fraction of training steps")
            recorded = timesteps[np.isfinite(timesteps)]
            if recorded.size:
                # The marker says where the recorded series starts (the first rollout's step).  A PPO continuation
                # continues diagnostics.npz from the prior session's file (DiagnosticsCallback.seed_prior_diagnostics),
                # so a continued stage's series normally starts where the run did; one that starts after a checkpoint
                # the stage continued from holds no row from before it (the prior file was missing or unreadable, or
                # the resume predates the continuation), and says so.  Any other same-stage resume (a SAC load, a
                # checkpoint without a step count) restarted the step counter and seeded nothing, wherever its
                # series starts: the steps before its checkpoint are not in this record, which says so first.
                first = float(recorded.min())
                label = f"training history recorded from step {first:,.0f}"
                resumes = _recorded_same_stage_resumes(stage_dir)
                restarted = [name for name, steps in resumes if steps is None]
                resumed = [steps for _, steps in resumes if steps is not None and steps < first]
                if restarted:
                    label += (
                        f" (a resume from {restarted[-1]} restarted the step counter: the steps before that "
                        "checkpoint are not in this record)"
                    )
                elif resumed:
                    label += (
                        f" (after the step-{min(resumed):,} checkpoint this stage resumed from: the rows before it "
                        "were not continued)"
                    )
                training.axvline(first / 1e6, color="C0", linestyle=":", linewidth=0.9, label=label)
            bar_key = _TRACKING_BAR_KEYS.get(str(profile))
            bar_value = curriculum.get(bar_key) if bar_key else None
            if isinstance(bar_value, (int, float)) and not isinstance(bar_value, bool):
                scope = "whole episode" if profile == FOLLOW_PROFILE else "cruise steps after settling"
                training.axhline(
                    float(bar_value),
                    color="C3",
                    linestyle="--",
                    label=f"{bar_key} {float(bar_value):.2f} (panel, {scope})",
                )
            ramp = _recorded_cruise_ramp(stage_dir)
            title = "Tracking fraction over training (training rollouts, the env's tolerances)"
            if ramp is not None:
                start_fraction, ramp_timesteps = ramp
                label = f"cruise ramp: commanded speeds {start_fraction:g} to 1 x the end state"
                # Clipped to the history's last rollout, so a run shorter than its ramp (a quick test) keeps the axis
                # its data spans; the label says the ramp goes on past it.
                last = float(recorded.max()) if recorded.size else float(ramp_timesteps)
                if ramp_timesteps > last:
                    length = (
                        f"{ramp_timesteps / 1e6:.1f}M" if ramp_timesteps >= 1_000_000 else f"{ramp_timesteps / 1e3:g}k"
                    )
                    label += f" (ramp to {length} continues past the run)"
                training.axvspan(
                    0.0,
                    min(float(ramp_timesteps), last) / 1e6,
                    color="0.6",
                    alpha=0.15,
                    linewidth=0,
                    label=label,
                )
                title = (
                    "Tracking fraction over training (training rollouts at the cruise ramp's commanded speeds, "
                    "the env's tolerances)"
                )
            training.set_ylim(-0.05, 1.05)
            training.set_xlabel("steps (millions)")
            training.set_ylabel("in-tolerance fraction")
            training.set_title(title, fontsize=10)
            training.grid(alpha=0.3)
            _safe_legend(training, loc="lower right", fontsize=8)
        else:
            training.axis("off")
            training.text(
                0.5,
                0.5,
                "Tracking fraction over training: not recorded (diagnostics.npz holds no tracking_in_tolerance)",
                ha="center",
                va="center",
                fontsize=10,
                color="0.3",
            )
        figure.tight_layout()
        if save_path is not None:
            figure.savefig(save_path, dpi=120, bbox_inches="tight")
            logger.info("Command tracking figure saved to: %s", save_path)
    except BaseException:
        plt.close(figure)
        raise
    if not show:
        plt.close(figure)
    return figure


#: The gated statistics of each profile the gate-progress view draws: ``(family, statistic, bar key, label)``.
_COMMAND_GATE_STATISTICS: dict[str, tuple[tuple[str, str, str, str], ...]] = {
    "walk": (
        ("cruise", "survival_lcb", "min_cruise_survival_lcb", "cruise survival LCB95"),
        ("cruise", "success_lcb", "min_cruise_success_lcb", "cruise success LCB95"),
        ("stand", "success_fraction", "min_stand_success_fraction", "stand success fraction"),
    ),
    "follow": (
        ("follow", "survival_lcb", "min_follow_survival_lcb", "follow survival LCB95"),
        ("follow", "success_lcb", "min_follow_success_lcb", "follow success LCB95"),
    ),
}


def _family_statistic(families: Any, family: str, statistic: str) -> float | None:
    """One family's statistic from a ``CommandTrackingResult.as_dict()`` families list, or ``None``."""
    import math

    for block in families or ():
        if isinstance(block, dict) and block.get("family") == family:
            value = block.get(statistic)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
                return None
            return float(value)
    return None


def plot_command_gate_progress(
    stage_dir: "str | Path",
    *,
    model_id: ModelId | None = None,
    verdict: bool | None = None,
    save_path: "str | Path | None" = None,
    show: bool = False,
) -> Any:
    """A ``command_tracking/v1`` stage's gate-progress view: its gated statistics at each checkpoint against the bars.

    One panel per gated statistic of the profile (walk: cruise survival and
    success LCB95, stand success fraction; follow: survival and success
    LCB95, and the paired difference against the reference when the gate
    declares it).  Each panel has

    * every handoff candidate the stage's choice ranked
      (``models/handoff_choice.json``: ``robust_best_model``,
      ``best_model``, the final pair) on the SELECTION panel, in the order
      training saved them (each zip's ``num_timesteps``), a filled marker
      for a candidate that passed and a ring for one that failed;
    * the certified handoff on the CERTIFICATION panel
      (``command_tracking_report.json``), a star;
    * the gate's bar, dashed.

    The last panel counts the certification panel's episodes failing each
    criterion, per family: which clause holds the stage back.

    The title states *verdict*, the stage's verdict (the judge's, which can
    refuse a report that records a pass); without one it says what the
    report records ("report records PASS"), never as the verdict.

    Returns the figure, or ``None`` when the stage has no report.
    Report-only; reads the stage directory and writes *save_path* only.
    """
    import math

    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    from .curriculum.checkpoints import HANDOFF_CHOICE_FILENAME
    from .curriculum.command_tracking_evidence import COMMAND_TRACKING_REPORT_JSON
    from .file_io import read_json_object
    from .task_fingerprint import read_checkpoint_attribute

    stage_dir = Path(stage_dir)
    layout = StageLayout(stage_dir)
    report = read_json_object(layout.file(COMMAND_TRACKING_REPORT_JSON))
    if report is None:
        return None
    profile = str(report.get("profile"))
    thresholds = _mapping(report.get("thresholds"))
    result = _mapping(report.get("result"))
    checkpoints = layout.checkpoints
    choice = read_json_object(checkpoints / HANDOFF_CHOICE_FILENAME) or {}

    candidates: list[tuple[str, int | None, dict[str, Any]]] = []
    for entry in choice.get("candidates") or ():
        if not isinstance(entry, dict) or not isinstance(entry.get("name"), str):
            continue
        steps = read_checkpoint_attribute(checkpoints / f"{entry['name']}.zip", "num_timesteps")
        candidates.append((entry["name"], int(steps) if isinstance(steps, (int, float)) else None, entry))
    candidates.sort(key=lambda item: (item[1] is None, item[1] if item[1] is not None else 0))
    checkpoint = _mapping(report.get("handoff")).get("checkpoint")
    certified = (checkpoint if isinstance(checkpoint, str) else "").removesuffix(".zip") or "the handoff"

    statistics = list(_COMMAND_GATE_STATISTICS.get(profile, ()))
    paired_bar = thresholds.get("min_follow_reference_delta_lcb")
    if profile == "follow" and paired_bar is not None:
        statistics.append(("", "paired_delta_lcb", "min_follow_reference_delta_lcb", "paired success difference LCB95"))
    panels = len(statistics) + 1
    columns = 2
    rows = math.ceil(panels / columns)
    figure, axes = plt.subplots(rows, columns, figsize=(13, 3.8 * rows), squeeze=False)
    try:
        title = model_display_name(model_id) if model_id is not None else stage_dir.name
        if verdict is None:
            stated = f"report records {'PASS' if report.get('passed') is True else 'FAIL'}"
        else:
            stated = "PASS" if verdict else "FAIL"
        figure.suptitle(
            f"{title} – {report.get('scored_gate_kind')} {profile} gate progress: {stated} ({stage_dir.name})",
            fontsize=13,
            fontweight="bold",
        )
        labels = [name if steps is None else f"{name}\n{steps:,} steps" for name, steps, _ in candidates]
        names = [name for name, _, _ in candidates]
        certified_x = names.index(certified) if certified in names else len(names)
        if certified not in names:
            labels.append(certified)
        selection_start = choice.get("selection_seed_start")
        for axis, (family, statistic, bar_key, label) in zip(axes.flat, statistics):
            xs: list[int] = []
            ys: list[float] = []
            for x, (_name, _steps, entry) in enumerate(candidates):
                value = _family_statistic(entry.get("families"), family, statistic)
                if value is None:
                    axis.annotate("n/a", (x, 0.0), ha="center", fontsize=8, color="0.4")
                    continue
                xs.append(x)
                ys.append(value)
                axis.plot(
                    [x],
                    [value],
                    marker="o",
                    markersize=8,
                    color="C0",
                    markerfacecolor="C0" if entry.get("passed") else "white",
                    linestyle="none",
                    label=f"selection panel (seeds from {selection_start})" if len(xs) == 1 else None,
                )
            if len(xs) > 1 and all(steps is not None for _, steps, _ in candidates):
                axis.plot(xs, ys, color="C0", linewidth=1.0, alpha=0.5)
            if statistic == "paired_delta_lcb":
                value = result.get("paired_delta_lcb")
                value = float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None
            else:
                value = _family_statistic(result.get("families"), family, statistic)
            if value is not None:
                axis.plot(
                    [certified_x],
                    [value],
                    marker="*",
                    markersize=14,
                    color="C3",
                    linestyle="none",
                    label=f"handoff panel, {certified} (seeds from {report.get('seed_start')})",
                )
            bar = thresholds.get(bar_key)
            if isinstance(bar, (int, float)) and not isinstance(bar, bool):
                axis.axhline(
                    float(bar), color="0.3", linestyle="--", linewidth=1.0, label=f"{bar_key} {float(bar):.2f}"
                )
            axis.set_xticks(range(len(labels)))
            axis.set_xticklabels(labels, fontsize=8)
            axis.set_xlim(-0.5, max(len(labels), 1) - 0.5)
            axis.set_ylim(-1.05 if statistic == "paired_delta_lcb" else -0.05, 1.05)
            axis.set_title(label, fontsize=10)
            axis.grid(alpha=0.3)
            _safe_legend(axis, loc="best", fontsize=7)

        failures_axis = axes.flat[len(statistics)]
        tallies = [
            (f"{block.get('family')}: {criterion}", int(count), int(block.get("n_episodes") or 0))
            for block in result.get("families") or ()
            if isinstance(block, dict)
            for criterion, count in sorted((block.get("criterion_failures") or {}).items())
        ]
        n_episodes = result.get("n_episodes")
        if tallies:
            positions = list(range(len(tallies)))
            failures_axis.barh(positions, [count for _, count, _ in tallies], color="C3", alpha=0.7, height=0.6)
            failures_axis.set_yticks(positions)
            failures_axis.set_yticklabels([name for name, _, _ in tallies], fontsize=8)
            failures_axis.invert_yaxis()
            for position, (_, count, total) in zip(positions, tallies):
                failures_axis.annotate(
                    f"{count} / {total}",
                    (count, position),
                    xytext=(4, 0),
                    textcoords="offset points",
                    va="center",
                    fontsize=8,
                )
            failures_axis.set_xlim(0, max(count for _, count, _ in tallies) * 1.25 + 0.5)
            failures_axis.xaxis.set_major_locator(MaxNLocator(integer=True))
            failures_axis.set_xlabel("episodes failing the criterion")
            failures_axis.grid(axis="x", alpha=0.3)
        else:
            failures_axis.axis("off")
            failures_axis.text(0.5, 0.5, "every episode passed every criterion", ha="center", va="center", color="0.3")
        failures_axis.set_title(
            f"Episodes failing each criterion (certification panel, {n_episodes} episodes)", fontsize=10
        )
        for axis in list(axes.flat)[panels:]:
            axis.axis("off")
        figure.tight_layout()
        if save_path is not None:
            figure.savefig(save_path, dpi=120, bbox_inches="tight")
            logger.info("Command gate progress figure saved to: %s", save_path)
    except BaseException:
        plt.close(figure)
        raise
    if not show:
        plt.close(figure)
    return figure
