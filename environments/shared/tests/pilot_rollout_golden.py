"""Golden rollouts of the pilot behavior recipes (decision D-D60, BEHAVIOR_RECIPES_PLAN §4.6).

Decision D-D60 moved the command-tracking reward, the tracking metrics and info
keys and the tracking dwell out of ``behavior_env.SpeciesBehaviorMixin`` into
``BaseDinoEnv``, where a manifest stage with a live ``[commands]`` table runs
the same code.  The original fixtures retain the rollouts before
the move. The current fixture replays the same pilot settings with integrated
root yaw, the revised command task and the live diagnostic keys.

Per pilot, two episodes: ``reset(seed=RESET_SEED)``, then an unseeded
``reset()`` on the same env, each stepped with a fixed uniform action
sequence until it terminates, truncates or reaches the spec's step count.
The fixture records, per episode:

* ``reset_sha256``: the observation, the reset ``info``, the command, the
  exact ``qpos`` and ``qvel``, the generator state and the push schedule;
* ``rewards``: every step's reward, exactly (JSON floats round-trip);
* ``step_sha256``: per step, the first 16 hex digits of a digest of the
  reward, both flags, the whole step ``info``, the observation and the
  command;
* ``episode_sha256``: one digest of every full step digest;
* ``portable``: the first :data:`PORTABLE_STEPS` steps, one row each in the
  order of :data:`PORTABLE_COLUMNS`: the reward, both flags, a digest of the
  info's key order, and the plain values of the info keys the move produced
  (:data:`PORTABLE_INFO_KEYS`: the tracking reward and total, the dwell, the
  command state and the tracking metrics, and the course keys around them).

Every digest hashes each value with its type (a ``numpy.float64`` and a
Python ``float`` of the same value differ, and arrays carry dtype and shape),
so a move that changes a type without changing a value shows.  The pilot's
``task_sha256`` is recorded beside the rollout.

The rollout crosses the MuJoCo solver and numpy's CPU-dispatched kernels, so
the digests are exact only in the numerics environment they were taken in
(:func:`numerics_environment`: Python, the C library, the machine, MuJoCo,
numpy and numpy's enabled CPU features).  The replay compares exactly where
that environment matches the fixture's and skips, naming the difference,
elsewhere, as ``digest_snapshot --exact`` is never a golden across machines.
The ``portable`` rows are the companion that runs on other machines too.
The replay compares their floats within a relative 1e-9 and the key order,
the flags, integers and strings exactly, wherever the MuJoCo release and
numpy's major version are the fixture's (:func:`portable_environment`),
which the repository's MuJoCo pin makes every CI job.  Python, the C library,
the CPU and numpy 2.x change only the last bits of a step: the digest
snapshot's 6-decimal reward captures, hundreds of steps long, held across
all four, and numpy 1.x, which promotes float32 differently, moved them.

Capture on the working tree that changes the measurement::

    PYTHONPATH=. python environments/shared/tests/pilot_rollout_golden.py --source-parent <parent>

Keep the original v2 fixtures as dated evidence. The first was captured at
769a657 before decision D-D60, with the Allosaurus pilot later recaptured on
the change that moved its plant to physics r3. The v3 fixture checks all
pilots against the integrated-heading measurement and hashes the complete
step info as emitted, including new diagnostic fields. To refresh one pilot
after a model-specific change, pass --pilot <species>/<embodiment>/<recipe>
and --out <file> together and retain the original capture.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np

from environments.shared.direction_commands import HEADING_MEASUREMENT

FIXTURE_SCHEMA = "mesozoic.phase-d-pilot-rollout-golden/v2"
FIXTURE_PATH = Path(__file__).resolve().parent / "fixtures" / "phase_d_pilot_rollout_golden.json"

INTEGRATED_YAW_SCHEMA = "mesozoic.phase-d-pilot-rollout-golden/v3"
INTEGRATED_YAW_PATH = FIXTURE_PATH.with_name("phase_d_pilot_rollout_golden_integrated_yaw.json")

RESET_SEED = 3042
ACTION_SEED = 20261123
EPISODES = 2
STEP_DIGEST_HEX = 16
#: Steps per episode in the ``portable`` rows.
PORTABLE_STEPS = 5
#: The step info keys whose values the ``portable`` rows keep: ``reward_total``, the tracking term and the dwell,
#: the command state's ``as_info()`` keys, the tracking metrics, and the behavior env's course keys.
PORTABLE_INFO_KEYS: tuple[str, ...] = (
    "reward_total",
    "reward_tracking",
    "tracking_dwell_s",
    "desired_heading",
    "desired_speed",
    "actual_heading",
    "heading_error_rad",
    "heading_active",
    "command_v_x",
    "command_v_y",
    "command_yaw_rate",
    "command_v_x_normalized",
    "command_v_y_normalized",
    "command_yaw_rate_normalized",
    "command_time_s",
    "command_event_id",
    "command_event_start_s",
    "command_target_source",
    "actual_v_x",
    "actual_v_y",
    "actual_speed",
    "actual_yaw_rate",
    "tracking_error_v",
    "tracking_error_yaw",
    "tracking_error_heading",
    "tracking_heading_active",
    "tracking_error_requested_speed",
    "tracking_command_in_tolerance",
    "tracking_in_tolerance",
    "course_progress_m",
    "course_reached",
)
#: The columns of one ``portable`` row.
PORTABLE_COLUMNS: tuple[str, ...] = ("reward", "terminated", "truncated", "info_keys_sha256", *PORTABLE_INFO_KEYS)
#: The tolerance a ``portable`` float is compared with (``math.isclose``).  A one-ulp nudge of the reset ``qpos``
#: or ``qvel`` moved these rows by at most 7e-12 relative and 5e-14 absolute; a 1% change of the tracking velocity
#: sigma moved eight of the nine pilots out of it.
PORTABLE_REL_TOL, PORTABLE_ABS_TOL = 1e-9, 1e-12

#: (species, embodiment, recipe, run_seed, action amplitude, steps per episode).  The seven
#: ``follow_direction`` pilots (three of them terminate early, so the fall path is covered), one terrain
#: recipe whose two episodes visit two terrain families, and a long ``follow_direction_speed`` rollout:
#: at run_seed 4250 its first episode switches at step 691 into a stop that holds to the end, and its
#: second starts on a stop at reset and switches to a moving event at step 587, so the tracking dwell's
#: event restart and the stop branch of the tracking metrics are both exercised.
PILOT_SPECS: tuple[tuple[str, str, str, int, float, int], ...] = (
    ("velociraptor_mongoliensis", "anatomical", "follow_direction", 4242, 0.3, 200),
    ("tyrannosaurus_rex", "anatomical", "follow_direction", 4242, 0.3, 200),
    ("brachiosaurus_altithorax", "anatomical", "follow_direction", 4242, 0.3, 200),
    ("dibothrosuchus_elaphros", "anatomical", "follow_direction", 4242, 0.3, 200),
    ("compsognathus_longipes", "anatomical", "follow_direction", 4242, 0.3, 200),
    ("compsognathus_longipes", "robot", "follow_direction", 4242, 0.3, 200),
    ("allosaurus_fragilis", "anatomical", "follow_direction", 4242, 0.3, 200),
    ("velociraptor_mongoliensis", "anatomical", "follow_direction_difficult_terrain", 4242, 0.3, 200),
    ("velociraptor_mongoliensis", "anatomical", "follow_direction_speed", 4250, 0.1, 1000),
)


def pilot_key(species: str, embodiment: str, recipe: str) -> str:
    """The fixture's name for one pilot capture."""
    return f"{species}/{embodiment}/{recipe}"


#: The Allosaurus pilot on its physics r3 plant (position servos, ``configs/plant_versions.toml`` note 28), captured
#: on the tree of the change that moved it (``--allosaurus``).
ALLOSAURUS_FIXTURE_PATH = FIXTURE_PATH.with_name("phase_d_pilot_rollout_golden_allosaurus_anatomical.json")
ALLOSAURUS_PILOT_SPECS: tuple[tuple[str, str, str, int, float, int], ...] = tuple(
    spec for spec in PILOT_SPECS if spec[:2] == ("allosaurus_fragilis", "anatomical")
)
#: Pilots whose plant later moved on purpose, by key, with the fixture each is replayed from: the first fixture keeps
#: the capture taken before the move of decision D-D60 as its record.
SUPERSEDED_PILOTS: dict[str, Path] = {pilot_key(*spec[:3]): ALLOSAURUS_FIXTURE_PATH for spec in ALLOSAURUS_PILOT_SPECS}


def numerics_environment() -> dict[str, Any]:
    """What the exactness of a rollout digest depends on, besides the repository tree."""
    import importlib

    import mujoco

    try:
        umath = importlib.import_module("numpy._core._multiarray_umath")
    except ImportError:  # pragma: no cover - numpy < 2 keeps the table under numpy.core
        umath = importlib.import_module("numpy.core._multiarray_umath")
    features: dict[str, bool] = getattr(umath, "__cpu_features__", {})
    return {
        "python": f"{platform.python_implementation()} {sys.version_info.major}.{sys.version_info.minor}",
        "libc": " ".join(platform.libc_ver()),
        "machine": platform.machine(),
        "mujoco": mujoco.__version__,
        "numpy": np.__version__,
        "numpy_cpu_features": sorted(name for name, enabled in features.items() if enabled),
    }


def portable_environment(environment: dict[str, Any] | None = None) -> dict[str, Any]:
    """What the ``portable`` rows depend on: the MuJoCo release and numpy's major version.

    *environment* is a :func:`numerics_environment` record (a fixture's); by default the running one.
    """
    recorded = numerics_environment() if environment is None else environment
    return {"mujoco": recorded["mujoco"], "numpy_major": str(recorded["numpy"]).split(".")[0]}


def plain(value: Any) -> Any:
    """*value* as the JSON scalar a ``portable`` row stores: a bool, an int, a float or a str."""
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return float(value)
    if isinstance(value, str):
        return value
    raise TypeError(f"no portable form for {type(value).__name__}")


def captured_step_info(info: dict[str, Any]) -> dict[str, Any]:
    """Encode the original pilot and command-free fixtures without changing their digests.

    Both fixtures hashed the duplicate column immediately after alternation_ratio.
    Require its absence on the live environment before reconstructing the old row.
    """
    assert "contact_asymmetry" not in info
    if "alternation_ratio" not in info:
        return info
    row = {}
    for key, value in info.items():
        row[key] = value
        if key == "alternation_ratio":
            row["contact_asymmetry"] = value
    return row


def portable_row(reward: Any, terminated: Any, truncated: Any, info: dict[str, Any]) -> list[Any]:
    """One ``portable`` row, in the order of :data:`PORTABLE_COLUMNS`."""
    keys = hashlib.sha256(json.dumps(list(info)).encode("utf-8")).hexdigest()[:STEP_DIGEST_HEX]
    return [plain(reward), plain(terminated), plain(truncated), keys, *(plain(info[key]) for key in PORTABLE_INFO_KEYS)]


def portable_differences(expected: list[list[Any]], actual: list[list[Any]]) -> list[str]:
    """Each (step, column) where *actual* leaves the tolerance, or the exact value, of *expected*."""
    if len(actual) != len(expected):
        return [f"{len(actual)} portable rows, expected {len(expected)}"]
    differences = []
    for step, (want_row, got_row) in enumerate(zip(expected, actual)):
        for column, want, got in zip(PORTABLE_COLUMNS, want_row, got_row, strict=True):
            if type(got) is not type(want):
                same = False
            elif isinstance(want, float):
                same = math.isclose(got, want, rel_tol=PORTABLE_REL_TOL, abs_tol=PORTABLE_ABS_TOL)
            else:
                same = got == want
            if not same:
                differences.append(f"step {step} {column}: {got!r} != {want!r}")
    return differences


def typed(value: Any) -> Any:
    """A JSON form of *value* that keeps its type: numpy scalars, Python scalars and arrays all differ."""
    if isinstance(value, np.ndarray):
        array = np.ascontiguousarray(value)
        return ["ndarray", array.dtype.str, list(array.shape), hashlib.sha256(array.tobytes()).hexdigest()]
    if isinstance(value, np.generic):
        name = f"numpy.{type(value).__name__}"
        if isinstance(value, np.floating):
            return [name, float(value).hex()]
        if isinstance(value, np.bool_):
            return [name, bool(value)]
        if isinstance(value, np.integer):
            return [name, str(int(value))]
        raise TypeError(f"no typed form for {name}")
    if isinstance(value, bool):
        return ["bool", value]
    if isinstance(value, int):
        return ["int", str(value)]
    if isinstance(value, float):
        return ["float", value.hex()]
    if isinstance(value, str):
        return ["str", value]
    if value is None:
        return ["none"]
    if isinstance(value, dict):
        return ["dict", [[str(key), typed(value[key])] for key in sorted(value, key=str)]]
    if isinstance(value, (list, tuple)):
        return [type(value).__name__, [typed(item) for item in value]]
    raise TypeError(f"no typed form for {type(value).__name__}")


def digest(value: Any) -> str:
    """The sha256 of :func:`typed` *value*."""
    payload = json.dumps(typed(value), separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


#: The locomote stage's ``[env]`` settings decision D-D62 added after the capture, by (species, embodiment): the
#: hold stage's settings of the locomote stage's stand-block terms, listed under ``stand_settings_from_hold`` in the model's
#: locomote.toml.  ``read_recipe`` builds a recipe on the locomote stage's ``[env]``, so the pilots of these models
#: inherit them; each term is at weight 0 in the locomote stage's ``[env]`` and the recipe env runs no stand block,
#: so they move no pilot reward or trajectory, only the pilot's task digest and those terms' diagnostic info keys.
#: Replay omits these settings to use the constructor defaults in effect at capture.
WALK_STAND_SETTINGS_SINCE_CAPTURE: dict[tuple[str, str], tuple[str, ...]] = {
    ("velociraptor_mongoliensis", "anatomical"): (
        "foot_contact_saturation_force",
        "leg_home_pose_tolerance",
        "floor_impact_settle_threshold_bw",
    ),
    ("tyrannosaurus_rex", "anatomical"): (
        "foot_contact_saturation_force",
        "foot_load_balance_min_support_force",
        "leg_home_pose_tolerance",
        "leg_home_pose_broad_fraction",
        "stance_width_reference",
        "foot_terms_min_support_force",
        "tail_home_pose_tolerance",
        "head_clearance_target",
        "head_clearance_tolerance",
        "neck_posture_reference",
        "leg_home_pose_reference",
    ),
}


#: The two quadruped pilots inherited a paid diagonal alternation term at commit 769a657.
#: Restore those weights only for the historical rollout and its task fingerprint.
GAIT_SYMMETRY_WEIGHT_AT_CAPTURE: dict[tuple[str, str], float] = {
    ("brachiosaurus_altithorax", "anatomical"): 2.2,
    ("dibothrosuchus_elaphros", "anatomical"): 2.0,
}


def build_pilot_env(species: str, embodiment: str, recipe: str, run_seed: int) -> Any:
    """Rebuild the unwrapped pilot with the locomote settings it inherited at capture.

    Restore the stand-term settings and gait weight only where the recipe inherits them.

    Training wraps it in ``Monitor(EpisodeManifestRecorder(...))``; neither wrapper changes a reward, a
    flag or an observation, and ``Monitor`` adds a wall-clock ``episode`` entry to the last step's info.
    """
    from environments.shared.model_id import ModelId
    from environments.shared.paths import REPOSITORY_ROOT
    from environments.shared.train_behaviors import create_behavior_env, read_recipe

    model_id = ModelId(species, embodiment)
    path = model_id.path(REPOSITORY_ROOT / "configs") / "behaviors" / f"{recipe}.toml"
    parsed, commands, terrain, env_kwargs = read_recipe(path, model_id)
    model = (species, embodiment)
    explicit = parsed.get("env", {})
    for key in WALK_STAND_SETTINGS_SINCE_CAPTURE.get(model, ()):
        if key not in explicit:
            env_kwargs.pop(key, None)
    if model in GAIT_SYMMETRY_WEIGHT_AT_CAPTURE and "gait_symmetry_weight" not in explicit:
        env_kwargs["gait_symmetry_weight"] = GAIT_SYMMETRY_WEIGHT_AT_CAPTURE[model]
    return create_behavior_env(model_id, commands=commands, terrain=terrain, run_seed=run_seed, **env_kwargs)


def _reset_state(env: Any, observation: Any, info: dict[str, Any]) -> dict[str, Any]:
    starts = getattr(env, "_push_schedule_starts", None)
    directions = getattr(env, "_push_schedule_directions", None)
    return {
        "observation": np.array(observation),
        "info": info,
        "command": np.array(env._command),
        "qpos": np.array(env.data.qpos, dtype=np.float64),
        "qvel": np.array(env.data.qvel, dtype=np.float64),
        "rng_state": env.np_random.bit_generator.state,
        "push_schedule_starts": None if starts is None else np.array(starts),
        "push_schedule_directions": None if directions is None else np.array(directions),
    }


# The shared observation and action methods changed all nine policy digests.
# Pin both sides of this one move (323b342 -> 1cf9557) for historical replays.
_POLICY_AT_CAPTURE = {
    # allosaurus_fragilis/anatomical
    "sha256:65f595d8135991e1ab320732934f8c26ccc0d0de4e1ee78b05e01e95d8bccf76": "sha256:fe4bfb134423fa0f26d26b5befdf21bcbd99b21f48d14b0a74e37ebcc790b4ce",
    # brachiosaurus_altithorax/anatomical
    "sha256:567b3ca1ec361a819ff66e8dd95d0b009174e3786e769ef70e2d94a59665440a": "sha256:c2a8ca187497af99de136b3f44c72b285f227d7be553672052bb8eb0edc5cd4e",
    # compsognathus_longipes/robot
    "sha256:97ce2da8ffdade14b3c4e91abbb3d1d4d6704cda7abfc5548c401575b95f9c6d": "sha256:00d94c7c621c3a5c4946d62359862219167a67ba7af69fe446a8d7397a99236a",
    # dibothrosuchus_elaphros/anatomical
    "sha256:7076925f6368fda2b289f1ed559bca77da6708aacced201e865d8d7165c7bfdd": "sha256:30bd1a94ccea9305430d75eae4a743de7d1f7151fb937c5e83731608898e90d4",
    # triceratops_horridus/anatomical
    "sha256:09bc46a43a1f93084740ec0253ede1546f185697083f896308a567dbfd7ca42b": "sha256:220da8e3829c6f7f583bdc64672581ffb5a02b13ad9dab65a4c48fce2a2a5069",
    # triceratops_horridus/robot
    "sha256:e140fbe179d898ba98a550c326ce0892f35d1c88124e0c1f0e513d223d879ac9": "sha256:741698069f68086ecb5d65440bce0a646441df1dc40525d5159de08e232e1f8c",
    # tyrannosaurus_rex/anatomical
    "sha256:2850a37ebb73280288109d73641317f55787b06a6595f566c33c8b171e01c0b7": "sha256:74fd4d1843a1396de596fe0db615b4cd46dd53cbd865fd39380658cbec863de3",
    # velociraptor_mongoliensis/anatomical
    "sha256:b3c068d3e37a6a750f6ab7b86ae9b828a5ffe2b607d30aba30c8da36b056d5b9": "sha256:efa13e7f07202cc3dda48cebb124991531df345a35dc0ed6838fd4f95f14e196",
}


# Only these frozen robot tasks (Hold, Recover and the integrated-yaw pilot)
# used touch as support. New captures always exercise the live floor reward.
_TOUCH_TASKS = {
    "sha256:870626bbd98fe3c6523a51b6e0791efcfca25b8dbe99135884e593cb7b249139",
    "sha256:952745e9e94b57b064aceb7937c5de872f85cafb8e70f34c964a9ecd561be14e",
    "sha256:a9cc248c7fd5034b7da67f9d2af16757c851c2d9b7468c4d9d23c613d81a350a",
}


def restore_captured_support(env: Any, recorded_task: str | None) -> None:
    """Use the species base's touch path only to reproduce a pinned historical fixture."""
    if recorded_task in _TOUCH_TASKS:
        assert env.REWARD_IMPLEMENTATION == "sole-floor-min/v1"
        env._sole_floor_minima = lambda: None


def rollout_task_sha256(task: dict[str, Any], recorded_task: str | None) -> str:
    """Write the live task, or reproduce a frozen fixture with its original interface.

    Only the pinned shared implementation can replay its predecessor. All
    live parameters, physics and commands still have to match exactly.
    """
    from environments.shared.task_fingerprint import _task_digest

    payload = task.copy()
    live = payload.pop("task_sha256")
    assert live == _task_digest(payload)
    if recorded_task is None or recorded_task == live:
        return str(live)
    policy = task["plant"]["policy_interface_sha256"]
    assert policy in _POLICY_AT_CAPTURE, f"unrecognised policy interface for replay: {policy}"
    payload["plant"] = {**task["plant"], "policy_interface_sha256": _POLICY_AT_CAPTURE[policy]}
    if recorded_task in _TOUCH_TASKS:
        assert payload["reward_implementation"] == "sole-floor-min/v1"
        del payload["reward_implementation"]
    if task["species"] in {"tyrannosaurus_rex", "dibothrosuchus_elaphros"}:
        # Only Dibothrosuchus Hold overrode the two MJX defaults at capture.
        dibothrosuchus_elaphros_hold = task["species"] == "dibothrosuchus_elaphros" and task["stage"] == 1
        gate, weight = (1.0, 0.8) if dibothrosuchus_elaphros_hold else (0.0, 0.0)
        mjx = {"foot_contact_gate": gate, "foot_contact_weight": weight}
        assert mjx.keys().isdisjoint(task["env"])
        payload["env"] = task["env"] | mjx
    return _task_digest(payload)


def capture_pilot(
    species: str,
    embodiment: str,
    recipe: str,
    run_seed: int,
    amplitude: float,
    steps: int,
    *,
    recorded_task: str | None = None,
) -> dict:
    """One pilot's record: its task digest and both episodes."""
    env = build_pilot_env(species, embodiment, recipe, run_seed)
    try:
        restore_captured_support(env, recorded_task)
        nu = int(np.prod(env.action_space.shape))
        actions = np.random.default_rng(ACTION_SEED).uniform(-amplitude, amplitude, size=(EPISODES, steps, nu))
        actions = actions.astype(np.float32)
        episodes = []
        for episode in range(EPISODES):
            observation, info = env.reset(seed=RESET_SEED if episode == 0 else None)
            reset_sha256 = digest(_reset_state(env, observation, info))
            rewards: list[float] = []
            step_digests: list[str] = []
            portable: list[list[Any]] = []
            ended_by = "steps"
            for t in range(steps):
                observation, reward, terminated, truncated, info = env.step(actions[episode, t])
                rewards.append(float(reward))
                step_digests.append(
                    digest(
                        {
                            "reward": reward,
                            "terminated": terminated,
                            "truncated": truncated,
                            "info": info,
                            "observation": np.array(observation),
                            "command": np.array(env._command),
                        }
                    )
                )
                if t < PORTABLE_STEPS:
                    portable.append(portable_row(reward, terminated, truncated, info))
                if terminated or truncated:
                    ended_by = "terminated" if terminated else "truncated"
                    break
            episodes.append(
                {
                    "seed": RESET_SEED if episode == 0 else None,
                    "length": len(rewards),
                    "ended_by": ended_by,
                    "reset_sha256": reset_sha256,
                    "rewards": rewards,
                    "step_sha256": [value[:STEP_DIGEST_HEX] for value in step_digests],
                    "episode_sha256": hashlib.sha256("".join(step_digests).encode("ascii")).hexdigest(),
                    "portable": portable,
                }
            )
        return {
            "species": species,
            "embodiment": embodiment,
            "recipe": recipe,
            "run_seed": run_seed,
            "action_amplitude": amplitude,
            "steps": steps,
            "task_sha256": rollout_task_sha256(env.task_fingerprint, recorded_task),
            "episodes": episodes,
        }
    finally:
        env.close()


def _source_commit() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "--short=7", "HEAD"], check=True, capture_output=True, text=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def build_fixture(
    *,
    source_commit: str | None = None,
    source_parent: str | None = None,
    specs: tuple[tuple[str, str, str, int, float, int], ...] = PILOT_SPECS,
) -> dict[str, Any]:
    """Record a committed tree or explicitly identify the parent of a working-tree capture."""
    source = (
        {"working_tree_parent": source_parent}
        if source_parent is not None
        else {"source_commit": _source_commit() if source_commit is None else source_commit}
    )
    return {
        "schema": INTEGRATED_YAW_SCHEMA,
        **source,
        "heading_measurement": HEADING_MEASUREMENT,
        "numerics_environment": numerics_environment(),
        "reset_seed": RESET_SEED,
        "action_seed": ACTION_SEED,
        "portable_columns": list(PORTABLE_COLUMNS),
        "captures": {pilot_key(*spec[:3]): capture_pilot(*spec) for spec in specs},
    }


def dumps(value: Any, indent: int = 0) -> str:
    """JSON with one line per list of scalars, so a capture's rewards and step digests stay one line each."""
    pad = " " * (indent + 1)
    if isinstance(value, dict) and value:
        items = [f"{pad}{json.dumps(key)}: {dumps(item, indent + 1)}" for key, item in value.items()]
        return "{\n" + ",\n".join(items) + "\n" + " " * indent + "}"
    if isinstance(value, list) and any(isinstance(item, (dict, list)) for item in value):
        items = [f"{pad}{dumps(item, indent + 1)}" for item in value]
        return "[\n" + ",\n".join(items) + "\n" + " " * indent + "]"
    return json.dumps(value, allow_nan=False)


def load_fixture(path: Path = FIXTURE_PATH) -> dict[str, Any]:
    with path.open() as stream:
        fixture: dict[str, Any] = json.load(stream)
    return fixture


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", type=Path, default=None, help="default: the selected fixture's path")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--source-commit")
    source.add_argument("--source-parent")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--pilot", choices=[pilot_key(*spec[:3]) for spec in PILOT_SPECS])
    selection.add_argument(
        "--allosaurus", action="store_true", help="the Allosaurus pilot's own fixture, captured on its physics r3 plant"
    )
    args = parser.parse_args(argv)
    specs = ALLOSAURUS_PILOT_SPECS if args.allosaurus else PILOT_SPECS
    if args.pilot:
        if not args.out:
            parser.error("--pilot needs --out to preserve the complete fixture")
        specs = tuple(spec for spec in PILOT_SPECS if pilot_key(*spec[:3]) == args.pilot)
    args.out = args.out or (
        INTEGRATED_YAW_PATH.with_name("phase_d_pilot_rollout_golden_integrated_yaw_allosaurus.json")
        if args.allosaurus
        else INTEGRATED_YAW_PATH
    )
    fixture = build_fixture(source_commit=args.source_commit, source_parent=args.source_parent, specs=specs)
    args.out.write_text(dumps(fixture) + "\n")
    print(f"wrote {args.out} ({len(fixture['captures'])} pilots)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
