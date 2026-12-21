"""Policy evaluation and video recording utilities.

Extracted from ``train_base.py`` for maintainability.  Contains the
evaluation loop, video recorder, and human-readable result logger.
"""

from __future__ import annotations

import logging
import math
import re
import zlib
from collections.abc import Iterator, Sequence
from contextlib import ExitStack, contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Callable, Mapping

from .constants import DEFAULT_POST_EVAL_EPISODES
from .episode_outcome import TaskOutcome, course_summary
from .model_id import ModelId
from .plant_contract import PlantIdentity
from .policy_loading import load_sb3_model
from .species_names import model_display_name
from .stage_manifest import _RUN_TIMESTAMP_SUFFIX, stage_display_name, stage_label, unknown_stage_message


def replay_seed(seed: int, stage: "int | str") -> int:
    """Deterministic replay-env seed, decorrelated from training/eval seeds.

    Integer stages keep the historical ``seed + 2000 + stage`` arithmetic so
    every existing replay stays reproducible. A semantic stage id maps to a
    stable small offset via crc32 — NOT ``hash()``, which varies per process
    — so the same stage replays the same episode on every run. Regression:
    the ``int + str`` form raised ``TypeError`` inside the best-effort
    replay recorder, which silently cost the recover stage both its
    replays in the field.
    """
    if isinstance(stage, int):
        return seed + 2000 + stage
    return seed + 2000 + (zlib.crc32(stage.encode("utf-8")) % 1000)


logger = logging.getLogger(__name__)

#: Seed for :func:`evaluate`'s environment.  Deliberately a fixed constant
#: rather than anything derived from a training seed: every CLI evaluation
#: — of two checkpoints from one run, or of the same checkpoint on
#: different days — then draws the same reset-noise sequence, so the panels
#: are paired and their differences are the policy's, not the resets'.
#: Before this the env was unseeded (``reset_noise_scale`` drew from OS
#: entropy) and no two ``eval`` invocations were comparable (review ER3).
DEFAULT_EVAL_SEED = 2000

STANCE_CAMERA_VIEWS: dict[str, dict[str, float]] = {
    # Fixed view angles make stance comparisons repeatable while preserving
    # each model's own tracking body and camera distance.
    "side": {"azimuth": 90.0, "elevation": -8.0},
    "front": {"azimuth": 180.0, "elevation": -8.0},
}
_STANCE_CAMERA_OVERRIDES: dict[ModelId, dict[str, dict[str, float]]] = {
    ModelId("tyrannosaurus_rex", "anatomical"): {"side": {"distance": 3.4}, "front": {"distance": 3.4}},
    # Its tall neck fits the default oblique and side views, but is cropped
    # when viewed head-on at the default 5 m distance.
    ModelId("brachiosaurus_altithorax", "anatomical"): {"front": {"distance": 9.0}},
}


def stance_camera_views(model_id: ModelId) -> dict[str, dict[str, float]]:
    """Shared view names and angles, with model-sized framing where needed."""
    overrides = _STANCE_CAMERA_OVERRIDES.get(model_id, {})
    return {name: {**preset, **overrides.get(name, {})} for name, preset in STANCE_CAMERA_VIEWS.items()}


# Keep the historical T. rex framing and the public preset name compatible.
TYRANNOSAURUS_REX_STAGE1_CAMERA_VIEWS = stance_camera_views(ModelId("tyrannosaurus_rex", "anatomical"))


def _policy_steps(model, env) -> Iterator[tuple[float, dict[str, Any]]]:
    """Step one deterministic episode on a single-worker evaluation VecEnv."""
    obs = env.reset()
    while True:
        action, _ = model.predict(obs, deterministic=True)
        obs, rewards, dones, infos = env.step(action)
        yield float(rewards[0]), infos[0]
        if dones[0]:
            return


def eval_policy(
    model,
    eval_env,
    success_keys: list[str],
    n_episodes: int = 30,
):
    """Evaluate a trained policy collecting per-episode metrics.

    Runs *n_episodes* deterministic rollouts and returns five lists, parallel
    but for *successes*:

    * **rewards** -- total reward per episode
    * **lengths** -- step count per episode
    * **fwd_vels** -- mean forward velocity per episode, NaN for incomplete telemetry
    * **successes** -- 1.0 if any *success_keys* triggered and the final
      step did not mark the episode unsuccessful, otherwise 0.0 for
      eligible starts. None in the same row for an ineligible start. An
      empty list when *success_keys* is empty (a model with no success event,
      whose species declares ``SUCCESS_KEYS = ()``), so the panel records no
      success rate rather than a zero no episode could have beaten
    * **distances** -- total distance traveled per episode (cumulative XY path)
    """
    from .metrics import mean_forward_velocity

    rewards: list[float] = []
    lengths: list[float] = []
    fwd_vels: list[float] = []
    successes: list[float | None] = []
    distances: list[float] = []

    for _ in range(n_episodes):
        ep_reward, ep_len = 0.0, 0
        ep_fwd: list[float] = []
        outcome = TaskOutcome()
        for reward, info in _policy_steps(model, eval_env):
            ep_reward += reward
            ep_len += 1
            if "forward_vel" in info:
                ep_fwd.append(float(info["forward_vel"]))
            if success_keys:
                outcome.record(info, success_keys)
        rewards.append(ep_reward)
        lengths.append(float(ep_len))
        fwd_vels.append(mean_forward_velocity(ep_fwd, ep_len))
        if success_keys:
            successes.append(outcome.success())
        # A stale path from an earlier step is not a terminal distance.
        distances.append(float(info.get("distance_traveled", float("nan"))))

    return rewards, lengths, fwd_vels, successes, distances


def _policy_reports(model, eval_env, success_keys: Sequence[str], n_episodes: int) -> Iterator[dict[str, Any]]:
    """One complete report per deterministic episode for CLI evaluation and training diagnostics."""
    from .metrics import LocomotionMetrics, env_dt

    dt = env_dt(eval_env)
    for _ in range(n_episodes):
        metrics = LocomotionMetrics(dt=dt, success_keys=success_keys)
        for reward, info in _policy_steps(model, eval_env):
            metrics.record_step(info, reward)
        yield metrics.compute()


def eval_policy_quality(
    model,
    eval_env,
    n_episodes: int = DEFAULT_POST_EVAL_EPISODES,
    *,
    success_keys: Sequence[str] = (),
) -> dict:
    """Measure quality, motion and course outcomes on the same checkpoint and sample."""
    from .metrics import LocomotionMetrics
    from .result_metrics import COURSE_COUNTS
    from .stance_diagnostics import STANCE_DEFINITION_KEYS, STANCE_INFO_KEYS

    reports = list(_policy_reports(model, eval_env, success_keys, n_episodes))
    agg = LocomotionMetrics.aggregate_episodes(reports)
    result: dict = {"post_eval_episodes": len(reports)}

    # A missing endpoint or incomplete velocity must not silently reduce the denominator.
    if reports and all(math.isfinite(row.get("distance_traveled", math.nan)) for row in reports):
        result["mean_distance_traveled"] = agg["mean_distance_traveled"]
    if reports and all("mean_forward_velocity" in row for row in reports):
        result["mean_forward_vel"] = agg["mean_mean_forward_velocity"]
        result["std_forward_vel"] = agg["std_mean_forward_velocity"]
    for key in (*COURSE_COUNTS, "mean_success_rate"):
        if key in agg:
            result[key] = agg[key]

    # Core performance
    for key in (
        "mean_episode_length",
        "mean_total_reward",
        "mean_elapsed_s",
        "mean_signed_forward_progress_m",
        "mean_xy_displacement_m",
        "mean_std_forward_velocity",
        "mean_max_forward_velocity",
        "max_forward_velocity",
        "mean_max_tilt_angle",
        "max_tilt_angle",
        "mean_max_root_abs_gyro_z_rad_s",
        "max_root_abs_gyro_z_rad_s",
        "mean_max_root_gyro_norm_rad_s",
        "max_root_gyro_norm_rad_s",
    ):
        if key in agg:
            result[f"eval_{key}"] = round(agg[key], 4)

    # Heading stability
    for key in (
        "mean_mean_heading_alignment",
        "std_mean_heading_alignment",
        "mean_std_heading_alignment",
    ):
        if key in agg:
            clean_key = key.replace("mean_mean_", "mean_").replace("mean_std_", "std_")
            result[f"eval_{clean_key}"] = round(agg[key], 4)

    # Posture quality
    for key in (
        "mean_mean_tilt_angle",
        "mean_mean_pelvis_height",
    ):
        if key in agg:
            clean_key = key.replace("mean_mean_", "mean_")
            result[f"eval_{clean_key}"] = round(agg[key], 4)

    # Reporting-only stance diagnostics. ``mean_mean_*`` is the mean of each
    # episode's timestep mean; ``std_mean_*`` captures episode variation.
    for field in STANCE_DEFINITION_KEYS:
        if field in agg:
            result[f"eval_{field}"] = agg[field]
    for metric in STANCE_INFO_KEYS:
        mean_key = f"mean_mean_{metric}"
        std_key = f"std_mean_{metric}"
        if mean_key in agg:
            result[f"eval_mean_{metric}"] = round(agg[mean_key], 4)
        if std_key in agg:
            result[f"eval_std_{metric}"] = round(agg[std_key], 4)

    # Reward component breakdown (cumulative per episode, averaged across episodes)
    for key, value in agg.items():
        if key.startswith("mean_reward_component_"):
            component = key.replace("mean_reward_component_", "")
            result[f"eval_reward_{component}"] = round(value, 4)

    # Termination reason distribution
    term_counts = agg.get("termination_counts")
    if term_counts:
        total = sum(term_counts.values())
        for reason, count in term_counts.items():
            result[f"eval_term_{reason}_pct"] = round(count / total, 4)

    return result


@contextmanager
def _replay_writers(mediapy, video: Path, fps: float, on_progress: Callable[[], None] | None):
    """Encode each view as it arrives. Publish only after every encoder closes successfully."""
    video.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=video.parent) as staging:
        with ExitStack() as streams:
            writers = {}

            def write_frame(frame, view=""):
                if view not in writers:
                    name = f"{video.stem}_{view}.mp4" if view else video.name
                    writer = mediapy.VideoWriter(
                        str(Path(staging) / name),
                        shape=frame.shape[:2],
                        dtype=frame.dtype,
                        fps=fps,
                        # Up to three simultaneous encoders share the replay worker.
                        ffmpeg_args=["-threads", "1"],
                    )
                    writers[view] = streams.enter_context(writer)
                writers[view].add_image(frame)

            yield write_frame
        for path in Path(staging).iterdir():
            path.replace(video.parent / path.name)
            if on_progress is not None:
                on_progress()


def record_stage_video(
    model,
    env_class: type,
    env_kwargs: dict,
    stage: "int | str",
    stage_dir,
    *,
    model_id: ModelId | None = None,
    algorithm: str = "ppo",
    seed: int = 42,
    vecnorm_path: str | None = None,
    max_steps: int | None = None,
    keep_frames: bool = True,
    label: str | None = None,
    output_dir: "str | Path | None" = None,
    plant_identity: PlantIdentity | None = None,
    camera_views: Mapping[str, Mapping[str, float]] | None = None,
    collect_stance_diagnostics: bool = False,
    on_progress: Callable[[], None] | None = None,
):
    """Record and save a video of the trained policy for a given stage.

    Record to the environment's episode horizon unless *max_steps* sets a
    shorter limit. The return value is the video path and the default view's
    frames. Stage publication sets *keep_frames* to false to stream all views
    without retaining the frames, returning ``None`` in their place.

    When *vecnorm_path* is provided, observations are normalized using the
    saved ``VecNormalize`` running statistics so the policy sees the same
    input distribution it was trained on.

    When *camera_views* is supplied, one additional synchronized video is
    written per named camera preset. When *collect_stance_diagnostics* is
    true, a per-frame ``*_stance.csv`` is written beside the replay, with each
    actuator's command, the policy's raw Gaussian mean before the action clip
    and the driven joint's position (``<actuator>_command``, ``_raw_mean``,
    ``_joint_pos``, :func:`~environments.shared.stance_diagnostics.policy_command_columns`);
    with a *model_id* it also carries each limb's mean normal force against
    the floor in newtons (``<label>_floor_force_n``) and the stance gate's
    binary down state (``<label>_floor_down``). Each box sole additionally has
    the step's signed fore-aft pad centre of pressure and the digits' share
    of the foot's load (``<label>_sole_cop_fore_aft``, ``<label>_digit_share``,
    :func:`~environments.shared.gait.pad_telemetry.pad_step_columns`); on a
    foot that declares a support span, the whole-foot centre of pressure and
    its toe and heel moment margins (``<label>_foot_cop_fore_aft``,
    ``<label>_toe_margin_nm``, ``<label>_heel_margin_nm``); and per digit its
    load share and, on a hinged digit, its load position
    (``<label>_<digit>_load_share``, ``<label>_<digit>_load_pos``), from
    the floor-truth recorder attached to the replay env. Playback
    follows the environment's control timestep, including 0.02 s species.

    *model_id* names the model the replay shows (decision D-D33): it checks
    the plant against the model's current identity and names the files
    ``<species>_<embodiment>_<algorithm>_<stage>[_<label>].mp4``.  ``None``
    records an unnamed replay with no plant check (``dino_...``); *model*
    is the SB3 policy.

    *output_dir* is where the video files land; it defaults to *stage_dir*
    for callers that predate the ``replays/`` subdirectory. *stage_dir* is
    still what identifies the stage in log messages, so the two are separate
    parameters rather than one overloaded path.

    *on_progress*, when given, is called after each step's frames are
    rendered and after each file is written: the replay worker's heartbeat
    (:mod:`~environments.shared.reporting.replay_worker`), which tells a
    slow software renderer from a hung one.  It must not raise.

    Requires the ``mediapy`` package (``pip install mediapy``).
    """
    try:
        import mediapy
    except ImportError:
        logger.warning("Skipping video for stage %s (mediapy not installed).", stage)
        return

    from .plant_contract import current_plant_identity, validate_environment_plant, validate_model_plant
    from .policy_loading import _ensure_sb3, load_vecnormalize

    sb3 = _ensure_sb3()
    if plant_identity is None and model_id is not None:
        plant_identity = current_plant_identity(model_id)
    subject = "unnamed model" if model_id is None else str(model_id)
    if plant_identity is not None:
        validate_model_plant(
            model,
            plant_identity,
            artifact=f"{subject} stage {stage} video model",
        )
    suffix = f"_{label}" if label else ""
    destination = Path(output_dir) if output_dir is not None else Path(stage_dir)
    prefix = "dino" if model_id is None else f"{model_id.species}_{model_id.embodiment}"
    video_path = destination / f"{prefix}_{algorithm.lower()}_{stage_label(stage)}{suffix}.mp4"
    with ExitStack() as resources:
        render_env = env_class(render_mode="rgb_array", **env_kwargs)
        resources.callback(render_env.close)
        if max_steps is None:
            max_steps = render_env.max_episode_steps
        if max_steps <= 0:
            raise ValueError("Replay length must be positive")
        if plant_identity is not None:
            validate_environment_plant(
                render_env,
                plant_identity,
                artifact=f"{subject} stage {stage} video environment",
            )

        vec_normalize = None
        if vecnorm_path and Path(vecnorm_path).exists():
            dummy_env = sb3["DummyVecEnv"]([lambda: env_class(**env_kwargs)])
            try:
                vec_normalize = load_vecnormalize(
                    vecnorm_path,
                    dummy_env,
                    plant_identity=plant_identity,
                    vec_normalize_cls=sb3["VecNormalize"],
                )
            except BaseException:
                dummy_env.close()
                raise
            resources.callback(vec_normalize.close)
            if plant_identity is not None:
                validate_model_plant(
                    vec_normalize,
                    plant_identity,
                    artifact=vecnorm_path,
                )
            vec_normalize.training = False
            vec_normalize.norm_reward = False

        obs, _ = render_env.reset(seed=replay_seed(seed, stage))
        control_dt = float(render_env.dt)
        fps = 1.0 / control_dt
        write_frame = resources.enter_context(_replay_writers(mediapy, video_path, fps, on_progress))
        frames: list[Any] | None = [] if keep_frames else None
        stance_rows: list[dict[str, float]] = []
        episode_reward = 0.0
        # The floor and pad columns of the stance CSV come from the floor-truth recorder, on
        # this replay env only and only when the CSV is written.
        pad_capture = (
            _attach_pad_recorder(render_env, model_id) if collect_stance_diagnostics and model_id is not None else None
        )
        terminated = truncated = False
        # The command columns of the stance CSV: read-only, and the raw mean is a second forward pass of the
        # observation predict was given, which draws nothing, so the replay and its video are unchanged.
        command_layout = None
        if collect_stance_diagnostics:
            from .stance_diagnostics import actuator_layout

            command_layout = actuator_layout(render_env)

        for step_index in range(max_steps):
            if vec_normalize is not None:
                obs_input = vec_normalize.normalize_obs(obs)
            else:
                obs_input = obs
            action, _ = model.predict(obs_input, deterministic=True)
            raw_mean = None
            if command_layout is not None:
                from .stance_diagnostics import policy_raw_mean

                raw_mean = policy_raw_mean(model, obs_input)
            obs, reward, terminated, truncated, info = render_env.step(action)
            if pad_capture is not None:
                pad_capture = _close_pad_step(pad_capture, action, reward)
            frame = render_env.render()
            write_frame(frame)
            if frames is not None:
                frames.append(frame)
            if collect_stance_diagnostics:
                from .stance_diagnostics import capture_stance_snapshot

                row = capture_stance_snapshot(render_env, info, step_index + 1, model_id=model_id)
                row.update(
                    time_s=(step_index + 1) * control_dt,
                    reward=float(reward),
                    terminated=float(terminated),
                    truncated=float(truncated),
                )
                if command_layout is not None:
                    from .stance_diagnostics import policy_command_columns

                    row.update(policy_command_columns(command_layout, render_env.unwrapped.data, action, raw_mean))
                stance_rows.append(row)
            if camera_views:
                camera = getattr(render_env, "_camera", None)
                if camera is None:
                    logger.warning("Skipping named camera views: environment did not expose an RGB camera.")
                    camera_views = None
                else:
                    original_camera = {name: getattr(camera, name) for name in ("azimuth", "elevation", "distance")}
                    try:
                        for view_name, preset in camera_views.items():
                            for attr, value in original_camera.items():
                                setattr(camera, attr, value)
                            for attr in ("azimuth", "elevation", "distance"):
                                if attr in preset:
                                    setattr(camera, attr, float(preset[attr]))
                            write_frame(render_env.render(), view_name)
                    finally:
                        for attr, value in original_camera.items():
                            setattr(camera, attr, value)
            episode_reward += reward
            if on_progress is not None:
                on_progress()
            if terminated or truncated:
                break

        if pad_capture is not None:
            _merge_pad_columns(pad_capture, stance_rows, terminated=bool(terminated), truncated=bool(truncated))

    if collect_stance_diagnostics:
        from .stance_diagnostics import write_stance_diagnostics_csv

        stance_path = video_path.with_name(f"{video_path.stem}_stance.csv")
        if write_stance_diagnostics_csv(stance_path, stance_rows) is not None:
            logger.info("  Saved stance diagnostics to: %s", stance_path)
    logger.info(
        "%s / %s / %s replay: reward=%.2f | %d frames | %.1f fps",
        subject if model_id is None else model_display_name(model_id),
        stage_display_name(stage),
        label or "default",
        episode_reward,
        step_index + 1,
        fps,
    )
    logger.info("  Saved to: %s", video_path)
    return str(video_path), frames


def _attach_pad_recorder(env: Any, model_id: ModelId) -> "tuple[Any, Any] | None":
    """Attach the stance CSV's floor recorder, even when the pad layout is empty.

    The floor-truth recorder (``gait.recorder``) reads the physics and never
    writes it, so the replay is the one an unrecorded replay shows.  A model
    the morphology cannot describe costs the floor and pad columns, never the replay.
    """
    try:
        from .gait.morphology import Morphology
        from .gait.pad_telemetry import PadLayout
        from .gait.recorder import SubstepContactRecorder

        morphology = Morphology.from_env(env, model_id)
        layout = PadLayout.from_morphology(morphology)
        return SubstepContactRecorder(env, morphology).attach(), layout
    except Exception:
        logger.warning(
            "Stance CSV floor and pad columns skipped: the %s replay env cannot be recorded.", model_id, exc_info=True
        )
        return None


def _close_pad_step(pad_capture: "tuple[Any, Any]", action: Any, reward: Any) -> "tuple[Any, Any] | None":
    """Close the step or detach the recorder and drop the floor and pad columns on failure."""
    recorder = pad_capture[0]
    try:
        recorder.end_step(action, float(reward))
        return pad_capture
    except Exception:
        logger.warning("Stance CSV floor and pad columns skipped: the replay could not be recorded.", exc_info=True)
        try:
            recorder.detach()
        except Exception:  # noqa: BLE001
            pass
        return None


def _merge_pad_columns(
    pad_capture: "tuple[Any, Any]", rows: list[dict[str, float]], *, terminated: bool, truncated: bool
) -> None:
    """Add each step's floor and applicable pad columns to its stance row, then detach.

    A value that is not finite (an unloaded pad, a limb carrying nothing) is
    left out of its row, as every unavailable measurement in the CSV is.
    """
    import numpy as np

    from .gait.events import down_mask
    from .gait.pad_telemetry import pad_step_columns
    from .stance_diagnostics import floor_support_definition

    recorder, layout = pad_capture
    try:
        trace = recorder.end_episode(terminated=terminated, truncated=truncated)
        columns = pad_step_columns(trace, layout)
        # Keep a missing reading distinct from a measured step with the foot up.
        down = np.where(np.isfinite(trace.leg_down_frac), down_mask(trace.leg_down_frac), np.nan)
        for index, label in enumerate(trace.labels):
            columns[f"{label}_floor_force_n"] = trace.leg_floor_mean[:, index]
            columns[f"{label}_floor_down"] = down[:, index]
        if rows and trace.length != len(rows):
            raise ValueError(f"{trace.length} recorded steps for {len(rows)} stance rows")
        definition = floor_support_definition()
        for step, row in enumerate(rows):
            row.update(definition)
            for name, values in columns.items():
                value = float(values[step])
                if math.isfinite(value):
                    row[name] = value
    except Exception:
        logger.warning("Stance CSV floor and pad columns skipped: the replay could not be reduced.", exc_info=True)
    finally:
        try:
            recorder.detach()
        except Exception:
            logger.warning("Could not detach the replay's floor-truth recorder.", exc_info=True)


#: ``stage{N}`` must match as a whole token: a raw substring scan reads
#: "stage1" inside "stage1b"/"stage10" and misclassifies the checkpoint.
_PATH_TOKEN_SPLIT = re.compile(r"[^A-Za-z0-9]+")


def detect_stage_from_path(model_path: str, *, model_id: ModelId | None = None) -> "int | str":
    """Infer the stage a checkpoint belongs to from its path, any layout.

    Walks path components deepest-first, so the stage directory next to the
    checkpoint always beats an outer folder that merely mentions a stage.
    Each component (with train()'s run timestamp stripped) goes through
    :func:`~environments.shared.stage_manifest.stage_ref_from_dirname`,
    which recognises ``stage{N}``, the ``NN_{id}`` layout (2026-08-20) and
    the bare id the 20260819 runs used, mapping a numbered id to its legacy
    number and passing a semantic id (``"recover"``) through.  Model-free
    (the default) only the reserved ids are recognised — an ``NN_<word>``
    directory cannot claim a stage on its own (decision D-A12); with
    *model_id*, any id that model's stage manifest declares (``05_follow_direction``
    -> ``"follow_direction"``) and nothing it does not.  Bare ids are the
    reserved four only in either mode.  Historical ``stage{N}`` references
    also match as whole tokens inside a component.  Falls back to stage 1,
    matching the historical default.
    """
    from .stage_manifest import LEGACY_STAGE_IDS, stage_ref_from_dirname

    legacy_tokens = {f"stage{number}": number for number in LEGACY_STAGE_IDS}
    for part in reversed(Path(model_path).parts):
        candidate = _RUN_TIMESTAMP_SUFFIX.sub("", part)
        ref = stage_ref_from_dirname(candidate, model_id=model_id)
        if ref is not None:
            return ref
        for token in _PATH_TOKEN_SPLIT.split(part):
            if token in legacy_tokens:
                return legacy_tokens[token]
    return 1


#: Legacy stage 3, ``behavior``: the hunt, whose nodes decision D-D59 removed.
_HUNT_LEGACY_NUMBER = 3


def _retired_hunt_path_component(
    model_path: str, stage_configs: "dict[int | str, Any]", model_id: ModelId
) -> "str | None":
    """The component of *model_path* naming the removed hunt stage, or None.

    Walks the components deepest-first as :func:`detect_stage_from_path`
    does and stops at the first one that names a stage.  A component names
    the hunt when it is ``stage3`` (or carries that token) or the reserved
    ``behavior`` id (``03_behavior``, bare ``behavior``) and the model
    declares no stage 3 — every committed model since decision D-D59.
    Model-aware detection reads an undeclared ``03_behavior`` as nothing
    and would fall back to stage 1 (the hold), so the check reads the
    component model-free as well.
    """
    from .stage_manifest import LEGACY_STAGE_IDS, stage_ref_from_dirname

    if _HUNT_LEGACY_NUMBER in stage_configs:
        return None
    legacy_tokens = {f"stage{number}": number for number in LEGACY_STAGE_IDS}
    for part in reversed(Path(model_path).parts):
        candidate = _RUN_TIMESTAMP_SUFFIX.sub("", part)
        ref = stage_ref_from_dirname(candidate, model_id=model_id)
        if ref is None and stage_ref_from_dirname(candidate) == _HUNT_LEGACY_NUMBER:
            return part
        if ref is not None:
            return part if ref == _HUNT_LEGACY_NUMBER else None
        for token in _PATH_TOKEN_SPLIT.split(part):
            if token in legacy_tokens:
                return part if legacy_tokens[token] == _HUNT_LEGACY_NUMBER else None
    return None


def _retired_stage_path_note(model_path: str, model_id: ModelId) -> "str | None":
    """Why *model_path*'s stage cannot be detected when its deepest stage component is a retired-id folder.

    Walks the components deepest-first as :func:`detect_stage_from_path`
    does: the first that names a live stage (any reading
    :func:`~environments.shared.stage_manifest.stage_ref_from_dirname` makes,
    with or without the model, or a whole ``stage{N}`` token) gives None, and
    the first named with a retired stage id gives its
    :func:`~environments.shared.stage_manifest.retired_stage_dir_message`.
    Detection would read such a folder as nothing and fall back to stage 1,
    scoring the checkpoint on the hold (decision D-D82 (5)).
    """
    from .stage_manifest import LEGACY_STAGE_IDS, RETIRED_STAGE_IDS, retired_stage_dir_message, stage_ref_from_dirname

    if not RETIRED_STAGE_IDS:
        return None
    legacy_tokens = {f"stage{number}" for number in LEGACY_STAGE_IDS}
    for part in reversed(Path(model_path).parts):
        note = retired_stage_dir_message(part)
        if note is not None:
            return note
        candidate = _RUN_TIMESTAMP_SUFFIX.sub("", part)
        if (
            stage_ref_from_dirname(candidate, model_id=model_id) is not None
            or stage_ref_from_dirname(candidate) is not None
        ):
            return None
        if any(token in legacy_tokens for token in _PATH_TOKEN_SPLIT.split(part)):
            return None
    return None


def evaluate(
    species_cfg,
    stage_configs: "dict[int | str, dict[str, Any]]",
    model_path: str,
    n_episodes: int = 30,
    render: bool = True,
    stage: "int | str | None" = None,
    algorithm: str = "ppo",
    allow_unnormalized: bool = False,
    seed: int = DEFAULT_EVAL_SEED,
) -> dict[str, Any]:
    """Evaluate a trained model, log the results and return the aggregate locomotion metrics.

    The VecNormalize sidecar is resolved with the trainer's own
    :func:`~environments.shared.policy_loading._resolve_vecnorm_sidecar`, so a
    periodic ``<prefix>_<steps>_steps.zip`` checkpoint finds its
    ``<prefix>_vecnormalize_<steps>_steps.pkl`` (review ER1).  A checkpoint
    with no sidecar under either convention **fails closed**: scoring it on
    raw observations evaluates a different policy.  ``allow_unnormalized``
    downgrades that to a loud warning.

    *seed* is applied to the environment once — after the model is loaded,
    since SB3's ``load()`` re-seeds the env with a checkpoint's saved
    training seed, and before the first reset — so every episode is drawn
    from one deterministic stream (see :data:`DEFAULT_EVAL_SEED`).

    When the stage is auto-detected, the deepest path component that names a
    stage decides: a folder named with a retired stage id is refused, saying
    why it does not resolve, while a file name carrying the legacy
    ``stage{N}`` token (the final and periodic checkpoints,
    ``stage1_final.zip``, prefixes decision D-D82 (2) keeps) is still read
    from that token, so under such a folder only ``best_model`` and
    ``robust_best_model`` are refused.  An explicit retired *stage* is refused
    naming its replacement.  Both refusals come before any environment is
    built (decision D-D82 (5)).
    """
    from .metrics import LocomotionMetrics
    from .plant_contract import current_plant_identity, validate_environment_plant, validate_model_plant
    from .policy_loading import _ensure_sb3, _resolve_vecnorm_sidecar, load_vecnormalize

    sb3 = _ensure_sb3()
    plant_identity = current_plant_identity(species_cfg.model_id)

    logger.info("Loading model from: %s", model_path)

    if stage is None:
        # The deepest stage component decides, so a folder named with a retired stage id is refused saying why
        # (decision D-D82 (5)) before the hunt check, which reads such a folder as no stage.
        retired_note = _retired_stage_path_note(model_path, species_cfg.model_id)
        if retired_note is not None:
            raise ValueError(
                f"auto-detection cannot read the stage of {model_path!r}: {retired_note}; pass --stage to name "
                "the stage of this model to evaluate it on"
            )
        hunt_component = _retired_hunt_path_component(model_path, stage_configs, species_cfg.model_id)
        if hunt_component is not None:
            # Never fall back to the hold: that scores a hunt policy on
            # another task (decision D-D59).
            raise ValueError(
                f"{model_path!r} names stage 3 (behavior, the hunt) in its path component {hunt_component!r}; "
                "the hunt nodes were removed by decision D-D59, so this model has no stage to evaluate it on. "
                "Evaluate a locomote checkpoint (--stage locomote) instead; a hunt checkpoint cannot be evaluated "
                "on the current plants (configs/plant_versions.toml note 24), so train hold afresh, then locomote."
            )
        stage = detect_stage_from_path(model_path, model_id=species_cfg.model_id)
        logger.info("Auto-detected stage %s from filename", stage)
    if stage not in stage_configs:
        raise ValueError(unknown_stage_message(stage, stage_configs))

    env_kwargs = stage_configs[stage]["env_kwargs"].copy()

    vecnorm_path = _resolve_vecnorm_sidecar(model_path)

    render_mode = "human" if render else None

    def _make_eval_env():
        env = species_cfg.env_class(render_mode=render_mode, **env_kwargs)
        try:
            validate_environment_plant(
                env,
                plant_identity,
                artifact=f"{species_cfg.model_id} stage {stage} evaluation environment",
            )
        except Exception:
            env.close()
            raise
        return sb3["Monitor"](env)

    vec_env = sb3["DummyVecEnv"]([_make_eval_env])

    if Path(vecnorm_path).exists():
        logger.info("Loading normalization stats from: %s", vecnorm_path)
        try:
            vec_env = load_vecnormalize(
                vecnorm_path,
                vec_env,
                plant_identity=plant_identity,
                vec_normalize_cls=sb3["VecNormalize"],
            )
        except Exception:
            vec_env.close()
            raise
        try:
            validate_model_plant(
                vec_env,
                plant_identity,
                artifact=vecnorm_path,
            )
        except Exception:
            vec_env.close()
            raise
        vec_env.training = False
        vec_env.norm_reward = False
    elif not allow_unnormalized:
        vec_env.close()
        raise FileNotFoundError(
            f"VecNormalize sidecar not found for {model_path!r} (probed {vecnorm_path!r}). "
            "Evaluating on unnormalized observations scores a different policy — pass "
            "--allow-unnormalized (allow_unnormalized=True) to proceed deliberately."
        )
    else:
        logger.warning(
            "No VecNormalize stats found (probed %s). UNNORMALIZED EVAL — results are not "
            "comparable to training-time metrics.",
            vecnorm_path,
        )

    alg_cls = sb3["SAC"] if algorithm == "sac" else sb3["PPO"]
    try:
        model = load_sb3_model(model_path, algorithm=alg_cls, env=vec_env)
        validate_model_plant(
            model,
            plant_identity,
            artifact=model_path,
        )
    except Exception:
        vec_env.close()
        raise

    # Seed AFTER the model is loaded and before the first reset.  A VecEnv
    # seed is only queued until the next reset, and SB3's ``load()`` runs
    # ``_setup_model`` -> ``set_random_seed(self.seed)`` -> ``env.seed(<training
    # seed>)`` for any checkpoint that carries a saved seed (``--override
    # ppo.seed=N``, external zips) — seeding earlier let that replace the
    # evaluation seed, and the panel was then paired on the TRAINING seed.
    vec_env.seed(seed)

    logger.info(
        "Evaluating %s for %d episodes (stage %s: %s, seed %d)...",
        model_display_name(species_cfg.model_id),
        n_episodes,
        stage,
        stage_display_name(stage, stage_configs[stage]["name"]),
        seed,
    )

    episode_reports = []
    try:
        reports = _policy_reports(model, vec_env, species_cfg.success_keys, n_episodes)
        for ep, report in enumerate(reports, start=1):
            episode_reports.append(report)

            velocity = report.get("mean_forward_velocity")
            tilt = report.get("mean_tilt_angle")
            logger.info(
                "  Episode %d: reward=%.2f, length=%d steps, mean forward velocity=%s, mean tilt=%s, ended=%s",
                ep,
                report["total_reward"],
                report["episode_length"],
                f"{velocity:.3f} m/s" if velocity is not None else "unavailable",
                f"{tilt:.2f} rad" if tilt is not None else "unavailable",
                report.get("termination_reason", "unknown"),
            )
    finally:
        vec_env.close()

    agg = LocomotionMetrics.aggregate_episodes(episode_reports)
    _log_eval_results(species_cfg, agg, n_episodes)
    return agg


def _log_eval_results(
    species_cfg,
    agg: dict,
    n_episodes: int,
):
    """Log formatted evaluation results."""
    from .stance_diagnostics import touch_rule_label

    logger.info("=" * 60)
    logger.info("Evaluation Results (%d episodes)", n_episodes)
    logger.info("=" * 60)

    logger.info("--- Core Performance ---")
    logger.info(
        "  Reward:       %.2f +/- %.2f",
        agg.get("mean_total_reward", 0),
        agg.get("std_total_reward", 0),
    )
    logger.info(
        "  Ep Length:    %.1f +/- %.1f",
        agg.get("mean_episode_length", 0),
        agg.get("std_episode_length", 0),
    )

    logger.info("--- Velocity ---")
    if "mean_mean_forward_velocity" in agg:
        logger.info(
            "  Forward velocity (active reference) %.3f +/- %.3f m/s",
            agg["mean_mean_forward_velocity"],
            agg["std_mean_forward_velocity"],
        )
    if "max_forward_velocity" in agg:
        logger.info(
            "  Peak forward velocity %.3f m/s (mean episode peak %.3f m/s)",
            agg["max_forward_velocity"],
            agg["mean_max_forward_velocity"],
        )
    if "mean_std_forward_velocity" in agg:
        logger.info("  Mean within-episode forward velocity SD %.3f m/s", agg["mean_std_forward_velocity"])
    for key, label, unit in (
        ("elapsed_s", "Simulated episode duration", "s"),
        ("signed_forward_progress_m", "Signed forward progress (active reference)", "m"),
        ("distance_traveled", "Episode XY path length", "m"),
        ("xy_displacement_m", "Net XY displacement from spawn", "m"),
    ):
        if f"mean_{key}" in agg:
            logger.info("  %s %.3f +/- %.3f %s", label, agg[f"mean_{key}"], agg[f"std_{key}"], unit)

    logger.info("--- Balance ---")
    if "mean_mean_pelvis_height" in agg:
        logger.info(
            "  %s above local ground %.3f +/- %.3f m",
            species_cfg.height_label,
            agg["mean_mean_pelvis_height"],
            agg["std_mean_pelvis_height"],
        )
    if "mean_mean_tilt_angle" in agg:
        logger.info("  Mean tilt %.3f +/- %.3f rad", agg["mean_mean_tilt_angle"], agg["std_mean_tilt_angle"])
    if "max_tilt_angle" in agg:
        logger.info(
            "  Peak tilt %.3f rad (mean episode peak %.3f rad)", agg["max_tilt_angle"], agg["mean_max_tilt_angle"]
        )

    if all(key in agg for key in ("mean_mean_root_gyro_z_rad_s", "mean_mean_root_abs_gyro_z_rad_s")):
        logger.info(
            "  Local gyro Z mean %+.3f rad/s, mean absolute %.3f rad/s",
            agg["mean_mean_root_gyro_z_rad_s"],
            agg["mean_mean_root_abs_gyro_z_rad_s"],
        )
    floor_duty = "mean_mean_floor_reward_unsupported_duty"
    touch_label = "Touch at reward threshold" if floor_duty in agg else "Reward touch"
    for channel, label in (("standard_touch", "Standard touch"), ("touch_reward", touch_label)):
        threshold = f"{channel}_threshold_n"
        duty = f"mean_mean_{channel}_unsupported_duty"
        if all(key in agg for key in ("touch_min_window_s", threshold, duty)):
            rule = touch_rule_label(
                agg[threshold],
                agg["touch_min_window_s"],
                reward=channel == "touch_reward",
                summed="mean_mean_touch_reward_sum_feet_n" in agg,
                maximum="mean_mean_touch_reward_max_foot_n" in agg,
            )
            logger.info("  %s unsupported %.2f%% (episode mean, %s)", label, 100 * agg[duty], rule)
            if channel == "touch_reward" and floor_duty in agg:
                logger.info("  Reward floor unsupported %.2f%% (episode mean, %s)", 100 * agg[floor_duty], rule)
    if "mean_mean_heading_alignment" in agg:
        logger.info("  Heading align:  %.3f", agg.get("mean_mean_heading_alignment", 0))
    if "course_eligible_starts" in agg:
        logger.info("  %s", course_summary(agg))
    elif "mean_success_rate" in agg:
        logger.info(
            "  Success rate:   %.1f%%",
            100.0 * agg.get("mean_success_rate", 0),
        )

    term_counts = agg.get("termination_counts")
    if term_counts:
        logger.info("--- Termination Reasons ---")
        for reason, count in sorted(term_counts.items(), key=lambda x: -x[1]):
            pct = 100.0 * count / n_episodes
            logger.info("  %-20s %d (%.0f%%)", reason, count, pct)

    logger.info("=" * 60)
