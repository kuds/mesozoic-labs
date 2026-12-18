"""One run's training history, associated judge records, checkpoint summaries and reference bands."""

from __future__ import annotations

import csv
import heapq
import math
from dataclasses import dataclass, field
from itertools import groupby
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from ...file_io import read_json_object
from ...gait import body_telemetry as _body
from ...gait.constants import SATURATION_ABS
from ...model_id import ModelId
from ...run_layout import stage_file
from .ledgers import (
    _number,
    band_counts,
    most_named,
    tally,
)
from .schema import (
    _JUDGE_FILE,
    _PARTNER_SIDE,
    _RIGHT_SIDES,
    _SHARE_KEYS,
    _SIDE,
    ACTUATOR_FRACTION_COLUMN,
    BAND_COUNTS,
    BAND_PREFIX,
    BAR_KEYS,
    DIAGNOSTICS_FILENAME,
    DIAGNOSTICS_SHARES,
    EXPLORATION_REFERENCE_STD,
    FLOOR_SUFFIXES,
    K3_CRITERIA_FILE,
    K3_CRITERION,
    K3_EPISODES,
    K3_HORIZON,
    K3_JOINT_MAX_FALLS,
    K3_JUDGE_SCHEMAS,
    K3_OWN_MAX_FALLS,
    K3_SLOT_STEPS,
    K3_SPAWNS,
    KEY_ACTUATORS,
    LR_PAGE_JOINTS,
    PLANT_IDENTITY_FILENAME,
    POLICY_PROBE_FILENAME,
    POSTURE_COLUMNS,
    ROLLOUT_ARRAYS,
    ROLLOUT_NAMED_SERIES,
    ROLLOUT_SHARE_LEVEL,
    ROLLOUT_SHARES,
    STAGE_CONFIG_FILENAME,
)


def _stem(name: str) -> str:
    return name[: -len("_act")] if name.endswith("_act") else name


def _side(label: str) -> tuple[str | None, str]:
    """``(side, rest)`` of a label with a side prefix (``r_hip_pitch_act`` -> ``("r", "hip_pitch_act")``; a bare foot
    label ``r`` -> ``("r", "")``), else ``(None, label)``."""
    if label in _PARTNER_SIDE:
        return label, ""
    match = _SIDE.match(label)
    return (match.group("side"), match.group("rest")) if match else (None, label)


def _fmt_steps(step: float) -> str:
    """A step count as millions, ``4.19M``."""
    return f"{step / 1e6:.2f}M" if step >= 1e6 else f"{step / 1e3:.0f}k"


def _pair_label(side: str | None, rest: str) -> str:
    """Keep fore and hind pairs distinct, including when their hinge names coincide."""
    if side in ("fr", "fl"):
        return f"front {rest}"
    if side in ("rr", "rl"):
        return f"rear {rest}"
    return rest


def _pairs(names: Sequence[str]) -> dict[str, tuple[int | None, int | None]]:
    """Action indices in right/left order for plotting, with unsided actuators in the first slot."""
    found: dict[str, list[int | None]] = {}
    for i, name in enumerate(names):
        side, rest = _side(_stem(name))
        entry = found.setdefault(_pair_label(side, rest), [None, None])
        entry[int(side is not None and side not in _RIGHT_SIDES)] = i
    return {joint: (entry[0], entry[1]) for joint, entry in found.items()}


def _left_equals_right(stds: np.ndarray, pairs: Mapping[str, tuple[int | None, int | None]]) -> bool | None:
    """Collapse a pair only if its two observed series agree exactly at every point."""
    both = [(right, left) for right, left in pairs.values() if right is not None and left is not None]
    if not both or not stds.size:
        return None
    return all(np.array_equal(stds[:, right], stds[:, left]) for right, left in both)


def _k3_points(run: RunHistory) -> list[dict[str, Any]]:
    """Only verified 20-spawn panels share a plot, its bars and the exploration lookup."""
    return [p for p in (run.k3 or {}).get("checkpoints", []) if p.get("verified")]


def _mapping(value: Any) -> Mapping[str, Any]:
    """*value* when it is a mapping, else an empty one."""
    return value if isinstance(value, Mapping) else {}


def _number_list(value: Any) -> list[float] | None:
    """*value* as a list of finite floats (a sigma vector), else ``None``."""
    if not isinstance(value, list) or not value:
        return None
    if not all(isinstance(item, (int, float)) and not isinstance(item, bool) for item in value):
        return None
    numbers = [float(item) for item in value]
    return numbers if all(math.isfinite(item) for item in numbers) else None


def _row_max(values: np.ndarray) -> np.ndarray:
    """(U, k) -> (U,): each row's largest finite value, NaN where none is finite."""
    finite = np.isfinite(values)
    largest: np.ndarray = np.where(finite.any(axis=1), np.where(finite, values, -np.inf).max(axis=1), np.nan)
    return largest


def rollout_series(
    shares: Mapping[str, np.ndarray],
    names: Sequence[str],
    key: str,
    *,
    level: float = ROLLOUT_SHARE_LEVEL,
    limit: int = ROLLOUT_NAMED_SERIES,
) -> tuple[list[tuple[str, np.ndarray]], np.ndarray | None, int]:
    """One drawn share (:data:`ROLLOUT_SHARES` *key*) split into named series and a summary of the rest.

    Each actuator at each bound (``<name> +`` the high bound, ``<name> -``
    the low one) whose share reaches *level* at some rollout is named, the
    highest peak first (then by actuator and bound), at most
    *limit* series. Returns the named ``(label, series)``,
    the per-rollout maximum over every other series (``None`` when none is
    left) and how many actuators those others cover.
    """
    high, low = (np.asarray(shares[k], dtype=float) for k in _SHARE_KEYS[key])
    candidates: list[tuple[float, int, int, str, np.ndarray]] = []
    for index, name in enumerate(names):
        for side, (sign, values) in enumerate((("+", high[:, index]), ("-", low[:, index]))):
            finite = values[np.isfinite(values)]
            peak = float(finite.max()) if finite.size else math.nan
            candidates.append((peak, index, side, f"{name} {sign}", values))
    over = sorted((c for c in candidates if math.isfinite(c[0]) and c[0] >= level), key=lambda c: (-c[0], c[1], c[2]))
    named = over[:limit]
    rest = [c for c in candidates if not any(c is n for n in named)]
    if not rest:
        return [(c[3], c[4]) for c in named], None, 0
    others = _row_max(np.column_stack([c[4] for c in rest]))
    return [(c[3], c[4]) for c in named], others, len({c[1] for c in rest})


def training_saturation_summary(run: "RunHistory") -> dict[str, Any]:
    """The JSON's ``training_saturation``: per actuator, the peak and last measured share at each bound."""
    shares = run.training_saturation
    if shares is None:
        return {"recorded": False, "why": run.training_saturation_why}
    high_key, low_key = DIAGNOSTICS_SHARES["training_saturated"]
    measured = np.flatnonzero(shares["rollout_rows"] > 0)
    last = int(measured[-1]) if measured.size else None
    per_actuator: dict[str, Any] = {}
    for index, name in enumerate(run.training_saturation_actuators):
        entry: dict[str, Any] = {}
        for sign, key in (("+", high_key), ("-", low_key)):
            values = shares[key][:, index]
            finite = values[np.isfinite(values)]
            entry[f"max{sign}"] = float(finite.max()) if finite.size else None
            entry[f"last{sign}"] = float(values[last]) if last is not None else None
        per_actuator[name] = entry
    return {
        "recorded": True,
        "source": f"{DIAGNOSTICS_FILENAME} {high_key} / {low_key}",
        "threshold": SATURATION_ABS,
        "rollouts": int(len(shares["timesteps"])),
        "rollouts_measured": int(measured.size),
        "per_actuator": per_actuator,
    }


def rollout_summary(run: "RunHistory", *, level: float = ROLLOUT_SHARE_LEVEL) -> dict[str, Any]:
    """The JSON's ``rollout_shares``: per actuator, each array's peak and last measured value, and the named series."""
    shares = run.rollout_shares
    if shares is None:
        return {"recorded": False, "why": run.rollout_why}
    rows = shares["rollout_rows"]
    measured = np.flatnonzero(rows > 0)
    steps = shares["timesteps"]
    names = run.rollout_actuators
    last = int(measured[-1]) if measured.size else None
    per_actuator: dict[str, Any] = {}
    for index, name in enumerate(names):
        entry: dict[str, Any] = {"max": {}, "last": {}, "first_at_level": {}}
        for key in ROLLOUT_ARRAYS:
            short = key[len("rollout_") :]
            values = shares[key][:, index]
            finite = values[np.isfinite(values)]
            if key.endswith("_share"):
                entry["max"][short] = float(finite.max()) if finite.size else None
            entry["last"][short] = float(values[last]) if last is not None else None
        for drawn, (high, low) in ROLLOUT_SHARES.items():
            either = np.maximum(shares[high][:, index], shares[low][:, index])
            hits = np.flatnonzero(np.isfinite(either) & (either >= level))
            entry["first_at_level"][drawn[len("rollout_") :]] = int(steps[hits[0]]) if hits.size else None
        per_actuator[name] = entry
    return {
        "recorded": True,
        "source": POLICY_PROBE_FILENAME,
        "rollouts": int(len(steps)),
        "rollouts_measured": int(measured.size),
        "rows_per_rollout": sorted({int(r) for r in rows[measured]}),
        "first_timesteps": int(steps[measured[0]]) if measured.size else None,
        "last_timesteps": int(steps[last]) if last is not None else None,
        "level": level,
        "actuator_names_source": run.rollout_actuator_source,
        "named": {
            key[len("rollout_") :]: [label for label, _ in rollout_series(shares, names, key, level=level)[0]]
            for key in ROLLOUT_SHARES
        },
        "per_actuator": per_actuator,
    }


def plant_check(stage: Path, model_id: ModelId | None, record: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Whether the checkout's physics is the run's: the stage's ``plant_identity.json`` against the manifest.

    Reads ``physics_sha256`` and ``physics_revision`` from the stage's
    ``plant_identity.json`` (else ``stage_config.json``'s ``plant_identity``)
    and the checkout's ``configs/plant_manifest.generated.json`` entry for
    *model_id*.  ``status`` is ``match``, ``differs`` or ``unchecked`` (with
    ``why``).
    """
    from ...paths import REPOSITORY_ROOT

    identity = read_json_object(stage_file(stage, PLANT_IDENTITY_FILENAME))
    source = PLANT_IDENTITY_FILENAME
    recorded = (record or {}).get("plant_identity")
    if identity is None and isinstance(recorded, Mapping):
        identity, source = dict(recorded), f"{STAGE_CONFIG_FILENAME} plant_identity"
    if identity is None:
        return {"status": "unchecked", "why": f"the stage records no {PLANT_IDENTITY_FILENAME}"}
    if model_id is None:
        return {"status": "unchecked", "why": "no model recorded"}
    manifest = read_json_object(REPOSITORY_ROOT / "configs" / "plant_manifest.generated.json") or {}
    entry = ((manifest.get("plants") or {}).get(model_id.species) or {}).get(model_id.embodiment)
    physics = entry.get("physics") if isinstance(entry, Mapping) else None
    if not isinstance(physics, Mapping):
        return {"status": "unchecked", "why": "the checkout's plant manifest has no entry for this model"}
    run = {"physics_sha256": identity.get("physics_sha256"), "physics_revision": identity.get("physics_revision")}
    checkout = {"physics_sha256": physics.get("sha256"), "physics_revision": physics.get("revision")}
    status = "match" if run["physics_sha256"] and run["physics_sha256"] == checkout["physics_sha256"] else "differs"
    return {"status": status, "source": source, "run": run, "checkout": checkout}


def actuator_names(
    model_id: ModelId | None, count: int, *, plant: Mapping[str, Any] | None = None
) -> tuple[list[str] | None, str]:
    """The env's actuator names in action order, from the checkout's MJCF of *model_id*, and where they came from.

    ``(None, why)`` when the model is unknown, MuJoCo is not importable, the
    MJCF does not compile, its actuator count is not *count*, or *plant*
    (:func:`plant_check`) says the checkout's physics differs from the run's:
    the actuators are then labelled by index.
    """
    if model_id is None:
        return None, "no model recorded"
    if plant is not None and plant.get("status") == "differs":
        run, checkout = plant.get("run") or {}, plant.get("checkout") or {}
        return None, (
            f"the checkout's physics (revision {checkout.get('physics_revision')}) differs from the run's "
            f"{plant.get('source', PLANT_IDENTITY_FILENAME)} (revision {run.get('physics_revision')}); actuators "
            "are labelled by index"
        )
    try:
        import mujoco

        from ...paths import ENVIRONMENTS_ROOT

        path = model_id.asset_path(ENVIRONMENTS_ROOT)
        model = mujoco.MjModel.from_xml_path(str(path))
    except Exception as exc:  # noqa: BLE001 - names are a label only
        return None, f"no actuator names ({type(exc).__name__}: {exc})"
    names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, i) or f"actuator[{i}]" for i in range(model.nu)]
    if len(names) != count:
        return None, f"the checkout's MJCF has {len(names)} actuators, the policy {count}"
    source = f"the checkout's MJCF ({path.relative_to(ENVIRONMENTS_ROOT.parent).as_posix()}), in actuator order"
    if plant is None or plant.get("status") != "match":
        why = (plant or {}).get("why", "no plant identity checked")
        return names, f"{source}; unchecked against the run's plant ({why})"
    return names, f"{source}; its physics sha256 matches the run's {plant.get('source', PLANT_IDENTITY_FILENAME)}"


def _bars(record: Mapping[str, Any]) -> dict[str, float | None]:
    curriculum = record.get("curriculum")
    curriculum = curriculum if isinstance(curriculum, Mapping) else {}
    return {key: (_number(curriculum.get(key)) if key in curriculum else None) for key in BAR_KEYS}


def _band(record: Mapping[str, Any]) -> dict[str, float] | None:
    for block in (record.get("reward_weights"), (record.get("task_fingerprint") or {}).get("env")):
        if isinstance(block, Mapping):
            band = {key: _number(value) for key, value in block.items() if str(key).startswith(BAND_PREFIX)}
            if band:
                return dict(sorted(band.items()))
    return None


def _head_target(record: Mapping[str, Any]) -> float | None:
    """The head_clearance reward's target height (m) the stage records (``reward_weights``), else ``None``."""
    weights = record.get("reward_weights")
    value = _number(weights.get("head_clearance_target")) if isinstance(weights, Mapping) else math.nan
    return value if math.isfinite(value) else None


def _edges(band: Mapping[str, float] | None) -> dict[str, float]:
    """The band's four edges (``lower``, ``upper``, ``pad_lower``, ``pad_upper``) that are finite."""
    edges = {
        name: (band or {}).get(f"{BAND_PREFIX}{name}", math.nan)
        for name in ("lower", "upper", "pad_lower", "pad_upper")
    }
    return {name: float(value) for name, value in edges.items() if math.isfinite(value)}


@dataclass
class RunHistory:
    """One stage directory's reduced training history."""

    stage_dir: Path
    label: str
    group: str | None = None
    files: dict[str, bool] = field(default_factory=dict)
    model_id: ModelId | None = None
    model_display: str | None = None
    seed: int | None = None
    run_id: str | None = None
    status: str | None = None
    progress_timesteps: int | None = None
    progress_written_at: str | None = None
    feet: list[str] = field(default_factory=list)
    #: The feet the ledger records a hip roll for (``<foot>_hip_roll_mean_deg``).
    hip_roll_feet: list[str] = field(default_factory=list)
    lr: dict[str, str] = field(default_factory=dict)
    evaluations: dict[str, Any] = field(
        default_factory=lambda: {"timesteps": np.zeros(0, dtype=np.int64), "columns": {}}
    )
    training: dict[str, Any] | None = None
    saturation: dict[str, Any] = field(default_factory=dict)
    bars: dict[str, float | None] = field(default_factory=dict)
    band: dict[str, float] | None = None
    #: The head_clearance reward's target height (``reward_weights.head_clearance_target``), when recorded.
    head_target: float | None = None
    #: Posture columns without a finite observation. See missing_reasons for known causes.
    posture_unmeasured: list[str] = field(default_factory=list)
    #: Body columns without a finite observation.
    body_unmeasured: list[str] = field(default_factory=list)
    #: BodyLayout groups keyed by actuator, in action order. Never infer a group from its name.
    actuator_groups: dict[str, str] = field(default_factory=dict)
    body_source: str = ""
    root_body: str | None = None
    missing_reasons: dict[str, str] = field(default_factory=dict)
    horizon_steps: int | None = None
    control_dt_s: float | None = None
    settle_steps: int | None = None
    #: The judge's K3 inputs read from the judge files a caller named (:func:`read_judge_k3`); ``None``: none named.
    k3: dict[str, Any] | None = None
    #: ``policy_probe.npz``'s per-update std and normalizer statistics and its bank (:func:`read_probe_series`).
    probe: dict[str, np.ndarray] | None = field(default=None, repr=False)
    #: The probe's actuator names (or ``actuator[<i>]``) and where they came from.
    probe_actuators: list[str] = field(default_factory=list)
    probe_actuator_source: str = ""
    #: The normalization's drift per checkpoint (:func:`obs_normalization`).
    obs_norm: dict[str, Any] = field(default_factory=dict, repr=False)
    #: The edges the outside-band counts read: the run's own band, else a reference (``band_edges_source`` says).
    band_edges: dict[str, float] = field(default_factory=dict)
    band_edges_source: str | None = None
    checkpoint_steps: dict[str, int | None] = field(default_factory=dict)
    saved_checkpoints: list[dict[str, Any]] = field(default_factory=list)
    policy_std: dict[str, Any] = field(default_factory=dict)
    plant: dict[str, Any] = field(default_factory=dict)
    actuators: list[str] | None = None
    actuator_source: str = ""
    #: ``policy_probe.npz``'s per-rollout arrays (:func:`read_rollout_shares`; never serialised whole), why they are
    #: absent, and the actuators they are labelled with (names, else ``actuator[<index>]``) and where those came from.
    rollout_shares: dict[str, np.ndarray] | None = field(default=None, repr=False)
    rollout_why: str | None = None
    rollout_actuators: list[str] = field(default_factory=list)
    rollout_actuator_source: str = ""
    #: ``diagnostics.npz``'s per-actuator saturated shares (:func:`read_training_saturation`), why they are absent,
    #: and the actuators they are labelled with.
    training_saturation: dict[str, np.ndarray] | None = field(default=None, repr=False)
    training_saturation_why: str | None = None
    training_saturation_actuators: list[str] = field(default_factory=list)
    absent: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    #: Per evaluation, its full-horizon rows of eval_episodes.csv (kept for the band counts and the gait ledger; never
    #: serialised).
    fh_rows: list[list[Mapping[str, str]]] = field(default_factory=list, repr=False)
    #: Whether the ledger records each episode's full horizon (``full_horizon`` or ``cause``), and its header: both
    #: as :func:`_full_horizon_rows` and the reader returned them (the gait ledger reads them; never serialised).
    fh_known: bool = False
    ledger_header: list[str] = field(default_factory=list, repr=False)
    #: The stage's name (``stage_config.json``'s ``name``), when recorded.
    stage_name: str | None = None
    #: The gait ledger's block (:func:`gait_ledger`), filled by :func:`load_run_history` (:func:`ledger_of` reads it).
    gait_ledger: dict[str, Any] = field(default_factory=dict, repr=False)
    robot_health: list[dict[str, Any]] = field(default_factory=list, repr=False)

    @property
    def band_active(self) -> bool:
        """True when the run's reward pays the fore-aft CoP band (``stance_cop_band_weight`` above 0)."""
        weight = (self.band or {}).get(f"{BAND_PREFIX}weight", math.nan)
        return math.isfinite(weight) and weight > 0.0

    @property
    def steps(self) -> np.ndarray:
        """The evaluation steps."""
        return np.asarray(self.evaluations.get("timesteps", np.zeros(0, dtype=np.int64)))

    @property
    def last_step(self) -> int:
        """The latest step this run's files show: an evaluation, a training episode, a checkpoint, progress.json or a
        judged checkpoint."""
        candidates = [int(self.steps[-1])] if self.steps.size else []
        if self.training is not None:
            candidates.append(int(self.training["window_end"][-1]))
        candidates += [step for step in self.checkpoint_steps.values() if isinstance(step, int)]
        candidates += [c["timesteps"] for c in self.saved_checkpoints if isinstance(c.get("timesteps"), int)]
        if self.progress_timesteps is not None:
            candidates.append(self.progress_timesteps)
        if self.rollout_shares is not None and self.rollout_shares["timesteps"].size:
            candidates.append(int(self.rollout_shares["timesteps"].max()))
        candidates += [p["timesteps"] for p in _k3_points(self)]
        return max(candidates) if candidates else 0

    @property
    def final_step(self) -> int | None:
        """The final checkpoint's step, else the step ``progress.json`` recorded once the stage ended."""
        if self.checkpoint_steps.get("final") is not None:
            return self.checkpoint_steps["final"]
        if self.status == "ended":
            return self.progress_timesteps
        return None

    @property
    def episodes_per_evaluation(self) -> list[int]:
        """The evaluation sizes seen, sorted."""
        episodes = self.series("episodes")
        return [] if episodes is None else sorted({int(n) for n in episodes if math.isfinite(n)})

    def column(self, column: str, stat: str = "mean") -> np.ndarray | None:
        """One reduced statistic of a column, or ``None`` when the column is absent."""
        entry = self.evaluations.get("columns", {}).get(column)
        return None if entry is None else entry[stat]

    def series(self, name: str) -> np.ndarray | None:
        """A per-evaluation count (``clean``, ``falls``, ...), or ``None`` when absent."""
        value = self.evaluations.get(name)
        return None if value is None else np.asarray(value, dtype=float)

    def action_labels(self, width: int) -> tuple[list[str] | None, str]:
        """Prefer the same layout for every action array of a run."""
        if not self.actuator_groups:
            return actuator_names(self.model_id, width, plant=self.plant)
        if width != len(self.actuator_groups):
            return None, f"body layout has {len(self.actuator_groups)} actuators, the series {width}"
        return list(self.actuator_groups), self.body_source

    def checkpoint_actuators(self) -> list[int]:
        """Use the work groups on the std page and in its table. Keep tail_3 as a separate reference."""
        names = self.actuators or []
        if self.actuator_groups:
            return [i for i, name in enumerate(names) if self.actuator_groups.get(name) == "legs" or "tail_3" in name]
        return [i for i, name in enumerate(names) if any(key in name for key in KEY_ACTUATORS)]


def load_body_metadata(run: RunHistory, path: Path) -> None:
    """Read the evaluation's own layout and clock. Old ledgers may use a compatible checkout for labels."""
    from ...training_diagnostics import recorded_timing

    metadata = None
    try:
        if path.is_file():
            with np.load(path, allow_pickle=False) as archive:
                run.horizon_steps, run.control_dt_s = recorded_timing(run.stage_dir, evals=archive)
                if _body.BODY_LAYOUT_KEY in archive:
                    metadata = _body.BodyLayout.decode_metadata(archive[_body.BODY_LAYOUT_KEY])
        else:
            run.horizon_steps, run.control_dt_s = recorded_timing(run.stage_dir)
        recorded = metadata is not None
        if metadata is None:
            if run.model_id is None or run.plant.get("status") == "differs":
                run.body_source = "no saved layout and no compatible model"
                return
            from ...gait.morphology import Morphology
            from ...species_registry import env_class

            env = env_class(run.model_id)()
            try:
                morphology = Morphology.from_env(env, run.model_id)
                metadata = _body.BodyLayout.from_env(env, morphology).report_metadata()
            finally:
                env.close()
        names, groups = metadata["actuator_names"], metadata["actuator_groups"]
        commands = [
            key.removesuffix(_body.COMMAND_SUFFIX) for key in run.ledger_header if key.endswith(_body.COMMAND_SUFFIX)
        ]
        if commands and commands != names:
            raise ValueError("actuator order differs from the evaluation ledger")
        run.actuator_groups = dict(zip(names, groups))
        root = metadata.get("root_body")
        run.root_body = root if isinstance(root, str) and root else None
        if recorded:
            run.body_source = f"{path.name} {_body.BODY_LAYOUT_KEY}"
            run.missing_reasons = {
                key: value for key, value in _mapping(metadata.get("reasons")).items() if isinstance(value, str)
            }
            settle = _whole(metadata.get("settle_steps"))
            if settle is not None and settle >= 0:
                run.settle_steps = settle
        else:
            run.body_source = f"checkout BodyLayout (plant {run.plant['status']})"
    except Exception as exc:  # noqa: BLE001 - the optional layout must not obscure the rest of a run
        run.body_source = f"no usable body layout ({type(exc).__name__}: {exc})"
        run.absent.append(run.body_source)


def set_band_edges(run: RunHistory, edges: Mapping[str, float], source: str) -> None:
    """Count *run*'s full-horizon episodes outside *edges* (``lower``, ``upper``, ``pad_lower``, ``pad_upper``)."""
    for key, *_ in BAND_COUNTS:
        run.evaluations.pop(key, None)
        run.evaluations.pop(f"{key}_n", None)
    run.band_edges = {name: float(value) for name, value in edges.items() if math.isfinite(value)}
    run.band_edges_source = source if run.band_edges else None
    if run.band_edges and run.fh_rows:
        counts = band_counts(run.fh_rows, run.feet, run.band_edges)
        for key, suffix, *_ in BAND_COUNTS:
            if key in counts and any(run.column(f"{foot}_{suffix}") is not None for foot in run.feet):
                run.evaluations[key] = counts[key]
                run.evaluations[f"{key}_n"] = counts[f"{key}_n"]


def reference_band(runs: Sequence[RunHistory]) -> dict[str, float] | None:
    """The band edges every run that pays the band shares, or ``None`` (none pays it, or they differ)."""
    found = {tuple(sorted(_edges(run.band).items())) for run in runs if run.band_active and _edges(run.band)}
    return dict(found.pop()) if len(found) == 1 else None


def apply_reference_band(runs: Sequence[RunHistory], edges: Mapping[str, float] | None = None) -> None:
    """Give each run without band edges of its own the *edges* (default: :func:`reference_band`) to count against."""
    edges = dict(edges) if edges is not None else reference_band(runs)
    if not edges:
        return
    text = ", ".join(f"{name} {value:+g}" for name, value in edges.items())
    for run in runs:
        if not run.band_edges:
            set_band_edges(run, edges, f"reference edges ({text}); this run does not pay the band")


def _robot_rows(run: RunHistory, path: Path, identity: str) -> Iterable[tuple[int, str, dict[str, Any]]]:
    """Stream one optional ledger in evaluation order. A broken file leaves the others readable."""
    filename = path.name
    if not path.is_file():
        return
    run.files[filename] = True
    try:
        with path.open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                step = int(row["timesteps"])
                if not row.get(identity) or not (row.get("episode") or "").isdigit():
                    raise ValueError(f"Missing {identity} or invalid episode at step {step}")
                yield step, filename, row
    except (OSError, csv.Error, KeyError, TypeError, ValueError) as exc:
        run.errors.append(f"{filename}: {exc}")


def _robot_health_history(run: RunHistory, training: Path) -> list[dict[str, Any]]:
    """Join the optional ledgers by timestep, keeping one evaluation in memory even across a v1 resume."""
    if run.model_id is not None and run.model_id.embodiment != "robot":
        return []
    from ...robot_eval import (
        ROBOT_JOINT_FILENAME,
        ROBOT_LEDGER_FILENAME,
        ROBOT_PART_FILENAME,
        ROBOT_POWER_FILENAME,
        summarize_panel,
    )

    files = {
        ROBOT_LEDGER_FILENAME: "actuator",
        ROBOT_JOINT_FILENAME: "joint",
        ROBOT_PART_FILENAME: "part",
        ROBOT_POWER_FILENAME: "power_status",
    }
    if not any((training / name).is_file() for name in files):
        return []
    counts = {int(step): int(n) for step, n in zip(run.steps, run.evaluations.get("episodes", []))}
    panels: dict[int, list[dict[str, Any]]] = {}
    streams = (_robot_rows(run, training / name, identity) for name, identity in files.items())
    merged = heapq.merge(*streams, key=lambda item: item[0])
    for step, group in groupby(merged, key=lambda item: item[0]):
        # A resumed run can change the hardware references. Keep legacy rows
        # unbound and never pool estimates from distinct profiles, even when
        # ledgers disagree at the same step (e.g. a partial checkpoint flush).
        profiles: dict[str, dict[str, list[dict[str, Any]]]] = {}
        for _, name, row in group:
            digest = row.get("hardware_digest") or ""
            if digest not in profiles:
                profiles[digest] = {filename: [] for filename in files}
            profiles[digest][name].append(row)
        panels[step] = []
        for records in profiles.values():
            count = counts.get(step) or len({r["episode"] for rows in records.values() for r in rows})
            try:
                panel = summarize_panel(
                    records[ROBOT_LEDGER_FILENAME],
                    episodes=count,
                    joints=records[ROBOT_JOINT_FILENAME],
                    parts=records[ROBOT_PART_FILENAME],
                    power=records[ROBOT_POWER_FILENAME],
                )
            except (KeyError, TypeError, ValueError) as exc:
                run.errors.append(f"Robot evaluation at {step}: {exc}")
                # A damaged drive row must not hide valid readings from the other ledgers.
                panel = summarize_panel(
                    [],
                    episodes=count,
                    joints=records[ROBOT_JOINT_FILENAME],
                    parts=records[ROBOT_PART_FILENAME],
                    power=records[ROBOT_POWER_FILENAME],
                )
            panels[step].append(panel)
    for step in counts.keys() - panels.keys():
        panels[step] = [summarize_panel([], episodes=counts[step])]
    return [{"timesteps": step, **panel} for step in sorted(panels) for panel in panels[step]]


def name_alarms(run: RunHistory) -> None:
    """Label each of *run*'s alarms with the actuators its flagged evaluations' flagged episodes name.

    Each ``run.saturation["runs"]`` entry gets ``actuators`` (the
    :func:`named_actuator` counts over its evaluations, most first) and
    ``named`` (:func:`most_named`: the actuator, over its signs); nothing when
    the ledger records no ``saturated_actuator``.
    """
    named = run.evaluations.get("flagged_actuators")
    if named is None:
        return
    for entry in run.saturation.get("runs", []):
        inside = [counts for step, counts in zip(run.steps.tolist(), named) if entry["from"] <= step <= entry["to"]]
        entry["actuators"] = tally(inside)
        entry["named"] = most_named(entry["actuators"])


# ---------------------------------------------------------------------------------------------- judge K3


def _whole(value: Any) -> int | None:
    """*value* as a whole number (an int, not a bool), else ``None``."""
    return int(value) if isinstance(value, int) and not isinstance(value, bool) else None


def _judge_point(path: Path, *, seed: int | None, final_step: int | None) -> tuple[dict[str, Any] | None, str]:
    """One judge file's K3 inputs, or ``(None, why it is not read)``."""
    match = _JUDGE_FILE.match(path.name)
    assert match is not None
    record = read_json_object(path)
    if record is None:
        return None, "unreadable (not a JSON object)"
    schema = record.get("schema")
    if not isinstance(schema, str) or schema not in K3_JUDGE_SCHEMAS:
        return None, f"judge schema {schema!r}: its K3 is not the one drawn here (read: {', '.join(K3_JUDGE_SCHEMAS)})"
    if record.get("mode") != "full" or record.get("smoke") is not False or record.get("noise_run") is not True:
        return None, f"not a full noise run (mode {record.get('mode')!r}, smoke {record.get('smoke')!r})"
    judged_seed = _whole(record.get("seed"))
    if seed is not None and judged_seed is not None and judged_seed != seed:
        return None, f"judged seed {judged_seed}, not the run's {seed}"
    blocks = {}
    issues: list[str] = []
    for name, key in (("joint", "noise_matched_control_joint"), ("own", "noise_matched_own")):
        block = record.get(key)
        falls = _whole(block.get("falls")) if isinstance(block, Mapping) else None
        episodes = _whole(block.get("n")) if isinstance(block, Mapping) else None
        if falls is None or episodes is None or not isinstance(block, Mapping):
            return None, f"no {key} falls and n"
        blocks[name] = (falls, episodes)
        issue = _k3_panel_issue(block, falls)
        if issue:
            issues.append(f"{key}: {issue}")
    slot = match.group("slot")
    if seed is None or judged_seed is None:
        issues.append("missing run or judge training seed")
    steps = _whole(_mapping(record.get("checks")).get("checkpoint_num_timesteps"))
    if steps is None or steps <= 0:
        issues.append("missing or invalid checks.checkpoint_num_timesteps")
        steps = None
    elif slot != "final" and int(slot) != steps:
        issues.append(f"checkpoint step {steps} disagrees with slot {slot}")
    elif final_step is not None and (steps > final_step or (slot == "final" and steps != final_step)):
        issues.append(f"checkpoint step {steps} inconsistent with run final step {final_step}")
    if str(record.get("steps")) != slot:
        issues.append(f"recorded slot {record.get('steps')!r} disagrees with {slot}")
    k3_slot = slot in ("final", str(K3_SLOT_STEPS))
    (joint, joint_n), (own, own_n) = blocks["joint"], blocks["own"]
    point: dict[str, Any] = {
        "file": path.name,
        "schema": schema,
        "judge": K3_JUDGE_SCHEMAS[schema],
        "slot": slot,
        "seed": judged_seed,
        "verified": not issues,
        "timesteps": steps,
        "k3_slot": k3_slot,
        "joint_falls": joint,
        "joint_episodes": joint_n,
        "own_falls": own,
        "own_episodes": own_n,
        # exp(log_std) of the judged checkpoint, the own-sigma test's noise: the leg std at this point, exactly.
        "own_sigma": _number_list(_mapping(record.get("noise_matched_own")).get("sigma_vector")),
    }
    if issues:
        point["panel_issues"] = issues
    if k3_slot and issues:  # K3's bars are set on its 20 episodes on spawns 3042-3061, as the scorers require
        point["joint_within_bar"] = point["own_within_bar"] = None
        point["within_bar_withheld"] = "; ".join(issues)
    elif k3_slot:
        point["joint_within_bar"] = joint <= K3_JOINT_MAX_FALLS
        point["own_within_bar"] = own <= K3_OWN_MAX_FALLS
    return point, ""


def _k3_panel_issue(block: Mapping[str, Any], falls: int) -> str:
    """Why a judge's noise panel is not the one K3's bars are set on, as the scorers check it, else ``""``.

    :data:`K3_EPISODES` episodes (``n``) on :data:`K3_SPAWNS` (the panel's ``seeds`` range), and,
    where the panel lists its episodes (``episodes_detail``), those spawns in order with ``falls`` the count of
    episodes short of the horizon (``reached_horizon`` false: the scorers' own count).
    """
    episodes = _whole(block.get("n"))
    if episodes != K3_EPISODES:
        return f"n {episodes}, not K3's {K3_EPISODES}"
    if not 0 <= falls <= episodes:
        return f"falls {falls} outside [0, {episodes}]"
    seeds = block.get("seeds")
    if not isinstance(seeds, list) or tuple(map(_whole, seeds)) != K3_SPAWNS:
        return f"spawns {seeds!r}, not K3's {K3_SPAWNS[0]}-{K3_SPAWNS[1]}"
    panel = range(K3_SPAWNS[0], K3_SPAWNS[1] + 1)
    fallen = block.get("fall_seeds")
    if "fall_seeds" in block and (
        not isinstance(fallen, list)
        or len(fallen) != falls
        or any(_whole(s) not in panel for s in fallen)
        or len(set(fallen)) != falls
    ):
        return "fall_seeds do not describe the recorded falls on this panel"
    detail = block.get("episodes_detail")
    if "episodes_detail" in block:
        if not isinstance(detail, list):
            return "malformed episodes_detail"
        rows = [row for row in detail if isinstance(row, Mapping)]
        if len(rows) != len(detail) or [_whole(row.get("seed")) for row in rows] != list(panel):
            return f"its episodes are not spawns {K3_SPAWNS[0]}-{K3_SPAWNS[1]} in order"
        for row in rows:
            reached = row.get("reached_horizon")
            if not isinstance(reached, bool):
                return "missing or invalid reached_horizon"
            if "length" in row:
                length = _whole(row["length"])
                if length is None or not 0 < length <= K3_HORIZON or reached != (length == K3_HORIZON):
                    return "episode length inconsistent with the K3 horizon"
        short = {row["seed"] for row in rows if not row["reached_horizon"]}
        if len(short) != falls:
            return f"falls {falls}, but {len(short)} of its episodes stop short of the horizon"
        if fallen is not None and short != set(fallen):
            return "fall_seeds disagree with episodes_detail"
    return ""


def read_judge_k3(directory: Path, *, seed: int | None = None, final_step: int | None = None) -> dict[str, Any]:
    """K3's inputs from *directory*'s judge files, read against the stance5 replication judge's K3: a readout.

    One point per ``judge_<steps>.json`` and ``judge_final.json`` (the judge's
    files per judged checkpoint; its other panels, ``judge_best.json``,
    ``judge_quick_<steps>.json`` and the like, are listed as not read): the
    joint-space noise falls (``noise_matched_control_joint``: ``falls`` of
    ``n``) and the own-sigma falls (``noise_matched_own``). A point requires
    the judge's own ``checks.checkpoint_num_timesteps``. The run's *final_step*
    is only a consistency check. A file of a judge whose K3 is not this one (a schema not
    in :data:`K3_JUDGE_SCHEMAS`), that is not a full noise run, records
    another seed than *seed*, or lacks the two blocks is skipped with the
    reason.  At K3's checkpoints (:data:`K3_SLOT_STEPS` and the final) each
    test says whether it is within its bar (:data:`K3_JOINT_MAX_FALLS`,
    :data:`K3_OWN_MAX_FALLS`), withheld (``None``, with
    ``within_bar_withheld``) when either panel is not K3's 20 episodes on
    spawns 3042-3061 (:func:`_k3_panel_issue`): a readout of the criterion
    on the judge's own numbers; whether a run holds is the scorer's to say
    (its missing-file, refusal and run-handling rules are not applied here).
    """
    out: dict[str, Any] = {
        "source": str(directory),
        "criterion": K3_CRITERION,
        "criteria_file": K3_CRITERIA_FILE,
        "bars": {"joint_space_falls_max": K3_JOINT_MAX_FALLS, "own_sigma_falls_max": K3_OWN_MAX_FALLS},
        "episodes": K3_EPISODES,
        "k3_checkpoints": [K3_SLOT_STEPS, "final"],
        "readout": "the judge's recorded falls against K3's bars, never a verdict",
        "judge_schemas_accepted": dict(K3_JUDGE_SCHEMAS),
        "schemas": [],
        "checkpoints": [],
        "skipped": [],
        "not_read": [],
    }
    if not directory.is_dir():
        out["why"] = f"no such directory: {directory}"
        return out
    points: list[dict[str, Any]] = []
    for path in sorted(directory.glob("judge_*.json")):
        if _JUDGE_FILE.match(path.name) is None:
            out["not_read"].append(path.name)
            continue
        try:
            point, why = _judge_point(path, seed=seed, final_step=final_step)
        except Exception as exc:  # noqa: BLE001 - a bad file costs its own point only
            point, why = None, f"{type(exc).__name__}: {exc}"
        if point is None:
            out["skipped"].append({"file": path.name, "why": why})
        else:
            points.append(point)
    points.sort(key=lambda p: (p["timesteps"] is None, p["timesteps"] or 0, p["file"]))
    out["checkpoints"] = points
    out["schemas"] = sorted({p["schema"] for p in points})
    sizes = sorted({p[key] for p in points for key in ("joint_episodes", "own_episodes")})
    if any(size != K3_EPISODES for size in sizes):
        out["note"] = (
            f"K3 requires {K3_EPISODES} episodes. Recorded sample sizes {sizes}. Only verified panels are drawn."
        )
    if not points:
        out["why"] = f"no judge_<steps>.json or judge_final.json with both noise panels in {directory}"
    return out


# ---------------------------------------------------------------------------------------------- marks


def resolve_marks(marks: Iterable["int | str"], runs: Sequence[RunHistory]) -> list[int]:
    """The marked steps, sorted: integers as given, and ``final`` as each run's final step (when it has one)."""
    steps: set[int] = set()
    for mark in marks:
        if isinstance(mark, str) and mark.strip().lower() == "final":
            steps.update(step for run in runs if (step := run.final_step) is not None)
        else:
            steps.add(int(mark))
    return sorted(steps)


# ---------------------------------------------------------------------------------------------- JSON


def _sig(value: Any) -> Any:
    """A JSON value: six significant digits, NaN and infinities as ``null``, arrays as lists."""
    if isinstance(value, np.ndarray):
        return [_sig(item) for item in value.tolist()]
    if isinstance(value, (list, tuple)):
        return [_sig(item) for item in value]
    if isinstance(value, Mapping):
        return {str(key): _sig(item) for key, item in value.items()}
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        number = float(value)
        return float(f"{number:.6g}") if math.isfinite(number) else None
    return value


def _at(run: RunHistory, step: int) -> int | None:
    """The index of the evaluation at *step*, or ``None``."""
    hits = np.flatnonzero(run.steps == step)
    return int(hits[0]) if hits.size else None


#: The checkpoint table's per-evaluation counts, in column order.
TABLE_COUNTS: tuple[str, ...] = (
    "episodes",
    "full_horizon",
    "screen_episodes",
    "clean",
    "falls",
    "saturation_episodes",
    "saturated",
    "max_sole_cop_fore_aft_over_bar_n",
    "max_sole_cop_fore_aft_over_bar",
    "foot_cop_outside_band_n",
    "foot_cop_outside_band",
    "sole_cop_outside_pad_band_n",
    "sole_cop_outside_pad_band",
    "max_sole_tilt_deg_over_bar_n",
    "max_sole_tilt_deg_over_bar",
    "max_sole_corner_lift_m_over_bar_n",
    "max_sole_corner_lift_m_over_bar",
)


def _screen_fields(run: RunHistory, index: int) -> dict[str, Any]:
    """Read all counts and telemetry from one in-training evaluation."""
    row: dict[str, Any] = {"evaluation_timesteps": int(run.steps[index]), "evaluation_role": "in_training_screen"}
    for count in TABLE_COUNTS:
        series = run.series(count)
        if series is not None:
            row[count] = series[index]
    named = run.evaluations.get("flagged_actuators")
    if named is not None:
        row["flagged_actuators"] = named[index]
    for column in [
        f"{foot}_{suffix}"
        for foot in run.feet
        for suffix in ("foot_cop_fore_aft", "sole_cop_fore_aft", *FLOOR_SUFFIXES)
    ]:
        values = run.column(column)
        if values is not None:
            row[column] = values[index]
    for column in (
        "max_sole_cop_fore_aft",
        "max_sole_tilt_deg",
        "max_sole_corner_lift_m",
        ACTUATOR_FRACTION_COLUMN,
        "actuator_force_frac_max",
    ):
        for stat, suffix in (("mean", ""), ("max", "_worst")):
            values = run.column(column, stat)
            if values is not None:
                row[f"{column}{suffix}"] = values[index]
    for column in ("com_fore_aft_mean_m", "floor_load_imbalance", *POSTURE_COLUMNS):
        values = run.column(column)
        if values is not None:
            row[column] = values[index]
    lowest = run.column("head_tip_height_min_m", "min")
    if lowest is not None:
        row["head_tip_height_min_m_worst"] = lowest[index]
    for key, column in run.lr.items():
        values = run.column(column)
        if values is not None:
            row[f"l_minus_r_{key}_deg" if key in LR_PAGE_JOINTS else f"{key}_deg"] = values[index]
    for column in ("tail_tip_chord_mean_deg", "legs_work_abs_j"):
        values = run.column(column)
        if values is not None:
            row[column] = values[index]
    return row


def checkpoint_rows(run: RunHistory, marks: Sequence[int]) -> list[dict[str, Any]]:
    """Keep in-training screens distinct from the post-update final and independent judge panels."""
    if not run.steps.size:
        return []
    final = run.final_step
    wanted: list[tuple[str, int, str]] = [
        (f"J {step:,}" + (" (final)" if step == final else ""), step, "final" if step == final else "periodic")
        for step in marks
        if step <= run.last_step
    ]
    for kind in ("robust_best", "best"):
        step = run.checkpoint_steps.get(kind)
        if isinstance(step, int):
            wanted.append((kind, step, kind))
    wanted.append(("last evaluation", int(run.steps[-1]), "periodic"))
    points = run.policy_std.get("checkpoints", [])
    rows = []
    for name, step, prefer in wanted:
        row: dict[str, Any] = {
            "at": name,
            "timesteps": step,
            "checkpoint_role": None if name == "last evaluation" else prefer,
            "evaluation_role": None,
            "evaluation_timesteps": None,
        }
        if prefer == "final":
            # PPO saves final after its update, even if a callback screened the same step.
            row["note"] = "Post-update checkpoint. The last training screen is shown separately."
        elif (index := _at(run, step)) is not None:
            row.update(_screen_fields(run, index))
        else:
            row["note"] = "No training screen at this step."
        entry = next((p for p in points if p["timesteps"] == step and p["kind"] == prefer), None)
        if entry is not None and run.actuators:
            row["std_checkpoint"] = entry["name"]
            for i in run.checkpoint_actuators():
                row[f"std_{_stem(run.actuators[i])}"] = entry["std"][i]
        rows.append(row)
    return rows


def _normalization_record(run: RunHistory) -> dict[str, Any]:
    """The JSON's ``obs_normalization``: every checkpoint's summary, the probe's check and the dense series' range
    (the per-update series stays in policy_probe.npz)."""
    record = {key: value for key, value in (run.obs_norm or {}).items() if key != "probe"}
    probe = (run.obs_norm or {}).get("probe")
    if probe is not None:
        dense = np.asarray(probe["shift_final_max"], dtype=float)
        steps = np.asarray(probe["timesteps"])
        record["probe"] = {
            **{key: value for key, value in probe.items() if key not in ("timesteps", "shift_final_max")},
            "updates": int(steps.size),
            "first_timesteps": int(steps[0]) if steps.size else None,
            "last_timesteps": int(steps[-1]) if steps.size else None,
            "shift_final_max_first": float(dense[0]) if dense.size else None,
        }
    return record


# ---------------------------------------------------------------------------------------------- exploration and K3


def leg_actuator_indices(names: Sequence[str], groups: Mapping[str, str] | None = None) -> list[int]:
    """The drives on the chains from the root to the feet, as used for mechanical work."""
    return [index for index, name in enumerate(names) if groups and groups.get(name) == "legs"]


def exploration_std(run: RunHistory) -> dict[str, Any] | None:
    """The leg actuators' exploration std over training: ``policy_probe.npz``'s per-update ``std_per_actuator``,
    else the checkpoint zips' ``exp(log_std)`` (:func:`read_policy_std`); ``None`` without either or names.

    Returns ``source``, ``timesteps`` (U,), ``std`` (U, legs), ``names`` (the leg actuators), ``tied`` (each
    left-right pair bitwise equal at every point, as the mirror-symmetric PPO keeps them), and ``width`` and
    ``leg_indices`` (the action's width and the leg actuators' places in it).
    """
    probe = run.probe or {}
    if "std" in probe and "timesteps" in probe and run.probe_actuators:
        names, std, steps = run.probe_actuators, probe["std"], probe["timesteps"]
        source = f"{POLICY_PROBE_FILENAME} std_per_actuator (every PPO update; float32)"
    else:
        points = [p for p in run.policy_std.get("checkpoints", []) if p.get("timesteps") is not None]
        if not points or not run.actuators:
            return None
        names, std = run.actuators, np.asarray([p["std"] for p in points], dtype=float)
        steps = np.asarray([p["timesteps"] for p in points], dtype=np.int64)
        source = f"the checkpoint zips' exp(log_std) ({len(points)} checkpoints; no {POLICY_PROBE_FILENAME})"
    legs = leg_actuator_indices(names, run.actuator_groups)
    if not legs or std.ndim != 2 or std.shape[1] != len(names):
        return None
    leg_names = [_stem(str(names[i])) for i in legs]
    pairs = _pairs(leg_names)
    values = std[:, legs]
    tied = all(None not in pair for pair in pairs.values()) and bool(_left_equals_right(values, pairs))
    return {
        "source": source,
        "timesteps": steps,
        "std": values,
        "names": leg_names,
        "tied": tied,
        "width": len(names),
        "leg_indices": list(legs),
    }


def exploration_why(run: RunHistory) -> str:
    """Why :func:`exploration_std` has nothing for *run*."""
    probe = run.probe or {}
    if "std" in probe and "timesteps" in probe:
        names, source = run.probe_actuators, run.probe_actuator_source
    elif run.policy_std.get("checkpoints"):
        names, source = run.actuators or [], run.actuator_source
    else:
        return f"no leg actuator std: no {POLICY_PROBE_FILENAME} std_per_actuator and no checkpoint zip's log_std read"
    if not leg_actuator_indices(names, run.actuator_groups):
        return f"no leg actuator group ({run.body_source or source or 'no actuator names'})"
    return "no leg actuator std"


def exploration_summary(run: RunHistory) -> dict[str, Any]:
    """The JSON's ``exploration``: the leg actuators' std source, and at each judged K3 point (``source``
    ``judge``) each leg actuator's std: the point's own sigma (``own_sigma``, the judge's ``noise_matched_own``
    ``sigma_vector``, exp(log_std) of the very weights K3 rolled), else the last update (or checkpoint) at or before
    it, which at a final point is the update before the last ``train()``.  ``std_source`` says which."""
    found = exploration_std(run)
    if found is None:
        return {"recorded": False, "why": exploration_why(run)}
    steps, std = found["timesteps"], found["std"]
    at_k3 = []
    for point in _k3_points(run):
        own = point.get("own_sigma")
        entry: dict[str, Any] = {
            "source": "judge",
            "timesteps": int(point["timesteps"]),
            "kind": point.get("kind") or point.get("slot"),
        }
        if isinstance(own, list) and len(own) == found["width"]:
            entry["std_source"] = "the judge's noise_matched_own sigma_vector"
            entry["std_timesteps"] = int(point["timesteps"])
            entry["std"] = {name: float(own[column]) for name, column in zip(found["names"], found["leg_indices"])}
        else:
            earlier = np.flatnonzero(steps <= int(point["timesteps"]))
            if not earlier.size:
                continue
            index = int(earlier[-1])
            entry["std_source"] = found["source"]
            entry["std_timesteps"] = int(steps[index])
            entry["std"] = {name: float(std[index, column]) for column, name in enumerate(found["names"])}
        at_k3.append(entry)
    return {
        "recorded": True,
        "source": found["source"],
        "leg_actuators": found["names"],
        "group_source": run.body_source,
        "pairs_tied": found["tied"],
        "points": int(steps.size),
        "reference": EXPLORATION_REFERENCE_STD,
        "leg_std_at_k3": at_k3,
    }
