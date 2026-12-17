"""Decode VecNormalize statistics through inert stand-ins and compare normalization across checkpoints."""

from __future__ import annotations

import math
import pickle
import re
from pathlib import Path
from typing import Any, Literal, Mapping

import numpy as np

from ...file_io import read_json_object
from ...model_id import ModelId

#: The VecNormalize pickles read for the normalization page (``<prefix>_vecnormalize_<steps>_steps.pkl`` and
#: ``<prefix>_final_vecnorm.pkl``, the pairs the judges load) and the probe's per-update statistics beside them.
_PERIODIC_VECNORM = re.compile(r"^(?P<prefix>.+)_vecnormalize_(?P<steps>\d+)_steps\.pkl$")
_FINAL_VECNORM = re.compile(r"^(?P<prefix>.+)_final_vecnorm\.pkl$")
#: An observation dimension whose variance is below this is flagged on the normalization page (a near-constant input
#: whose normalized value the epsilon dominates).
FLAT_VARIANCE = 1e-6
#: The probe's bank row whose normalized value the normalization page follows (the settled statue, the first seed).
NORMALIZATION_BANK_ROW = "statue_settled"


class _Inert:
    """A stand-in for a class a VecNormalize pickle names (SB3's ``VecNormalize`` and ``RunningMeanStd``,
    gymnasium's ``Box``, numpy's random generator parts): it keeps the arguments and state it is given and runs no
    code."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self._args = args

    def __setstate__(self, state: Any) -> None:
        if isinstance(state, tuple) and len(state) == 2 and isinstance(state[1], dict):
            state = {**(state[0] or {}), **state[1]}  # (dict, slots) state
        if isinstance(state, dict):
            self.__dict__.update(state)
        else:
            self._state = state


def _stub(name: str) -> type:
    return type(name, (_Inert,), {})


class _NumpyData(_Inert):
    """numpy data a pickle describes, kept as data: none of it reaches numpy's own unpickling.

    numpy's ``ndarray.__setstate__``, ``_frombuffer`` and dtype ``__setstate__``
    trust the pickle: called as a pickle names them, a dtype state whose flags
    deny the object field it declares, or ``numpy.ndarray(shape, object,
    buffer)``, builds an array of object pointers forged from the pickle's
    bytes, and reading it crashes the process (measured, 2026-10-25).  So the
    stub unpickler resolves numpy's helpers to these records, and the report
    decodes only the values it reads (:func:`_decoded`), from their raw bytes,
    through :data:`_DECODABLE_DTYPES`.
    """


class _DtypeData(_NumpyData):
    """``numpy.dtype(code, align, copy)`` and its state ``(version, byte order, sub-array, names, fields, ...)``."""


class _ArrayData(_NumpyData):
    """numpy's ``_reconstruct(ndarray, shape, typecode)`` and its state ``(version, shape, dtype, Fortran, bytes)``."""


class _BufferData(_NumpyData):
    """numpy's ``_frombuffer(buffer, dtype, shape, order[, axis_order])`` (a protocol-5 pickle's array)."""


class _ScalarData(_NumpyData):
    """numpy's ``scalar(dtype, bytes)``."""


#: The dtypes a decoded value may have: plain booleans, integers and floats; never an object, a structure or a
#: sub-array.
_DECODABLE_DTYPES = frozenset({"b1", "i1", "i2", "i4", "i8", "u1", "u2", "u4", "u8", "f2", "f4", "f8"})


def _refused(what: str) -> pickle.UnpicklingError:
    return pickle.UnpicklingError(f"refused: {what}")


def _decoded_dtype(data: Any) -> np.dtype:
    """The plain numeric dtype *data* (a :class:`_DtypeData`) describes; refused otherwise."""
    if not isinstance(data, _DtypeData):
        raise _refused(f"a {type(data).__name__} where a numpy dtype belongs")
    code = data._args[0] if data._args else None
    if not isinstance(code, str) or code not in _DECODABLE_DTYPES:
        raise _refused(f"dtype {code!r} is not a plain number")
    state = getattr(data, "_state", None)
    order = "|"
    if state is not None:
        if not isinstance(state, tuple) or len(state) < 5 or any(part is not None for part in state[2:5]):
            raise _refused(f"dtype {code!r} with a sub-array or fields")
        order = state[1]
    if order not in ("<", ">", "|", "="):
        raise _refused(f"dtype byte order {order!r}")
    return np.dtype(f"{order}{code}" if order in ("<", ">") else code)


def _decoded_shape(shape: Any) -> tuple[int, ...]:
    if isinstance(shape, int) and not isinstance(shape, bool):
        shape = (shape,)
    if not isinstance(shape, tuple) or not all(
        isinstance(size, int) and not isinstance(size, bool) and size >= 0 for size in shape
    ):
        raise _refused(f"array shape {shape!r}")
    return shape


def _from_bytes(raw: Any, dtype: np.dtype, shape: tuple[int, ...], order: Literal["C", "F"]) -> np.ndarray:
    """A copy of the array *raw* holds; refused unless it is exactly ``prod(shape)`` items of *dtype*."""
    if not isinstance(raw, (bytes, bytearray)):
        raise _refused(f"array data of type {type(raw).__name__}")
    count = math.prod(shape)
    if len(raw) != count * dtype.itemsize:
        raise _refused(f"{len(raw)} bytes for {count} items of {dtype.str}")
    if count == 0:
        return np.zeros(shape, dtype=dtype)
    array: np.ndarray = np.frombuffer(bytes(raw), dtype=dtype).reshape(shape, order=order).copy()
    return array


def _decoded(value: Any) -> Any:
    """A value the report reads from a VecNormalize pickle: a numpy array or scalar decoded from its raw bytes
    (:data:`_DECODABLE_DTYPES` only), a Python number or ``None`` as it is; anything else is refused."""
    if isinstance(value, _ArrayData):
        state = getattr(value, "_state", None)
        if not isinstance(state, tuple) or len(state) != 5:
            raise _refused("an array state that is not (version, shape, dtype, Fortran, bytes)")
        _version, shape, dtype, fortran, raw = state
        return _from_bytes(raw, _decoded_dtype(dtype), _decoded_shape(shape), "F" if fortran else "C")
    if isinstance(value, _BufferData):
        if len(value._args) not in (4, 5):
            raise _refused("a protocol-5 array that is not (buffer, dtype, shape, order[, axis order])")
        raw, dtype, shape, order, *axes = value._args
        decoded_shape = _decoded_shape(shape)
        if order == "K" and axes and axes[0] is not None:
            axis_order = _decoded_shape(axes[0])
            if sorted(axis_order) != list(range(len(decoded_shape))):
                raise _refused(f"axis order {axis_order!r}")
            return _from_bytes(raw, _decoded_dtype(dtype), decoded_shape, "C").transpose(axis_order)
        if order not in ("C", "F"):
            raise _refused(f"array order {order!r}")
        return _from_bytes(raw, _decoded_dtype(dtype), decoded_shape, order)
    if isinstance(value, _ScalarData):
        if len(value._args) != 2:
            raise _refused("a numpy scalar that is not (dtype, bytes)")
        return _from_bytes(value._args[1], _decoded_dtype(value._args[0]), (1,), "C")[0]
    if value is None or (isinstance(value, (int, float)) and not isinstance(value, bool)):
        return value
    raise _refused(f"a {type(value).__name__} where a number or a numeric array belongs")


#: What a VecNormalize pickle may name, and what it gets: records of numpy's dtype, array, protocol-5 buffer and
#: scalar reconstruction (:class:`_NumpyData`, decoded only where the report reads them), and an inert stand-in for
#: everything else (measured on SB3 2.9's pickles: VecNormalize, RunningMeanStd, the Box of its observation space
#: and that Box's numpy Generator, PCG64 and SeedSequence).  No numpy, SB3 or gymnasium code runs while a pickle
#: loads; anything else is refused.
_PICKLE_ALLOWED: dict[tuple[str, str], Any] = {
    ("numpy", "dtype"): _DtypeData,
    ("numpy", "ndarray"): _stub("ndarray"),
    **{(module, "_reconstruct"): _ArrayData for module in ("numpy._core.multiarray", "numpy.core.multiarray")},
    **{(module, "scalar"): _ScalarData for module in ("numpy._core.multiarray", "numpy.core.multiarray")},
    **{(module, "_frombuffer"): _BufferData for module in ("numpy._core.numeric", "numpy.core.numeric")},
    ("numpy.random._pickle", "__generator_ctor"): _stub("Generator"),
    ("numpy.random._pickle", "__bit_generator_ctor"): _stub("BitGenerator"),
    ("numpy.random._pickle", "__randomstate_ctor"): _stub("RandomState"),
    ("numpy.random.bit_generator", "__pyx_unpickle_SeedSequence"): _stub("SeedSequence"),
    ("numpy.random.bit_generator", "SeedSequence"): _stub("SeedSequence"),
    ("numpy.random._pcg64", "PCG64"): _stub("PCG64"),
    ("numpy.random._mt19937", "MT19937"): _stub("MT19937"),
    ("numpy.random._generator", "Generator"): _stub("Generator"),
    ("stable_baselines3.common.vec_env.vec_normalize", "VecNormalize"): _stub("VecNormalize"),
    ("stable_baselines3.common.running_mean_std", "RunningMeanStd"): _stub("RunningMeanStd"),
    ("environments.shared.mirror_kl_ppo", "SymmetricRunningMeanStd"): _stub("SymmetricRunningMeanStd"),
    ("gymnasium.spaces.box", "Box"): _stub("Box"),
}


class _StubUnpickler(pickle.Unpickler):
    """An unpickler that resolves only :data:`_PICKLE_ALLOWED`: records of numpy's reconstruction helpers, and
    inert stand-ins for the classes a VecNormalize pickle names.  Nothing is imported or run from numpy, SB3 or
    gymnasium while it loads, and no other global (``os.system``, ``builtins.eval``, ...) can be named: it raises
    ``pickle.UnpicklingError``."""

    def find_class(self, module: str, name: str) -> Any:
        found = _PICKLE_ALLOWED.get((module, name))
        if found is None:
            raise pickle.UnpicklingError(f"refused: {module}.{name} is not a VecNormalize pickle's class")
        return found


def read_vecnormalize_stats(path: Path) -> dict[str, Any]:
    """A VecNormalize pickle's observation statistics through :class:`_StubUnpickler`: float64 ``mean`` and ``var``,
    ``count``, ``epsilon`` and ``clip_obs``, each decoded from its raw bytes as a plain number (:func:`_decoded`).
    Raises on a refused class or value, or a pickle that holds none of them."""
    with path.open("rb") as handle:
        wrapper = _StubUnpickler(handle).load()
    rms = getattr(wrapper, "obs_rms", None)
    mean, var = _decoded(getattr(rms, "mean", None)), _decoded(getattr(rms, "var", None))
    if mean is None or var is None:
        raise ValueError(f"{path.name}: no obs_rms mean and var (a dict observation, or not a VecNormalize)")
    return {
        "mean": np.asarray(mean, dtype=np.float64),
        "var": np.asarray(var, dtype=np.float64),
        "count": float(np.asarray(_decoded(getattr(rms, "count", math.nan)), dtype=np.float64)),
        "epsilon": float(_decoded(getattr(wrapper, "epsilon", 1e-8))),
        "clip_obs": float(_decoded(getattr(wrapper, "clip_obs", 10.0))),
    }


def list_vecnormalize_pickles(models_dir: Path, final_step: int | None) -> list[dict[str, Any]]:
    """The periodic and final VecNormalize pickles in *models_dir*: ``{"name", "kind", "timesteps", "path"}`` by step,
    the final one (at *final_step*, else after every periodic one) last."""
    if not models_dir.is_dir():
        return []
    found = []
    for path in sorted(models_dir.iterdir()):
        periodic, final = _PERIODIC_VECNORM.fullmatch(path.name), _FINAL_VECNORM.fullmatch(path.name)
        if periodic is not None:
            found.append(
                {"name": path.name, "kind": "periodic", "timesteps": int(periodic.group("steps")), "path": path}
            )
        elif final is not None:
            found.append({"name": path.name, "kind": "final", "timesteps": final_step, "path": path})
    found.sort(key=lambda c: (c["kind"] == "final", c["timesteps"] if c["timesteps"] is not None else 0, c["name"]))
    return found


def _shift(mean: np.ndarray, reference_mean: np.ndarray, reference_var: np.ndarray, epsilon: float) -> np.ndarray:
    """A fixed raw input's change in normalized units: ``(mean - reference_mean) / sqrt(reference_var + epsilon)``."""
    shift: np.ndarray = (mean - reference_mean) / np.sqrt(reference_var + epsilon)
    return shift


def _scale(var: np.ndarray, reference_var: np.ndarray, epsilon: float) -> np.ndarray:
    """The normalization's change of scale, ``0.5 ln((var + epsilon) / (reference_var + epsilon))``."""
    scale: np.ndarray = 0.5 * np.log((var + epsilon) / (reference_var + epsilon))
    return scale


def observation_labels(model_id: ModelId | None, width: int) -> tuple[list[str], str]:
    """Each observation dimension's name from the checkout's ``configs/<species>/<embodiment>/mirror_map.json``
    (``observation[i].name``), else ``obs[<index>]``, and where the names came from."""
    fallback = [f"obs[{index}]" for index in range(width)]
    if model_id is None:
        return fallback, "index (no model recorded)"
    from ...paths import REPOSITORY_ROOT

    path = REPOSITORY_ROOT / "configs" / model_id.species / model_id.embodiment / "mirror_map.json"
    record = read_json_object(path)
    entries = (record or {}).get("observation")
    if not isinstance(entries, list) or len(entries) != width:
        return fallback, "index (no mirror_map.json of this width)"
    names = [str(entry.get("name")) if isinstance(entry, Mapping) else fallback[i] for i, entry in enumerate(entries)]
    return names, f"{path.relative_to(REPOSITORY_ROOT).as_posix()} observation names"


def obs_normalization(
    models_dir: Path,
    *,
    final_step: int | None,
    probe: Mapping[str, np.ndarray] | None,
    model_id: ModelId | None,
) -> dict[str, Any]:
    """The observation normalization's drift per checkpoint (page ``18_obs_normalization``; report only).

    From each periodic and the final VecNormalize pickle (:func:`read_vecnormalize_stats`, float64), per
    checkpoint *k* and observation dimension: ``shift_prev`` (:func:`_shift` against checkpoint *k - 1*),
    ``scale_prev`` (:func:`_scale`), and ``shift_final`` / ``scale_final`` against the final pickle; their maximum
    and median over the dimensions; the three dimensions whose ``|shift_prev|`` peaks highest over the run, by
    name; dimensions whose variance is under :data:`FLAT_VARIANCE`; and the probe bank's settled-statue
    observation as each checkpoint's normalization sees it, ``clip((o - mean) / sqrt(var + epsilon))``, its
    change from the checkpoint before (max and Euclidean norms).  From ``policy_probe.npz`` (float32, every PPO
    update): the same ``shift_final`` against the final pickle (else the last row), and at each pickle's step
    that is a probe row, whether the pickle cast to float32 equals that row (the two read one object with no env
    step between; reported, never raised).
    """
    out: dict[str, Any] = {"checkpoints": [], "probe": None, "errors": []}
    entries = list_vecnormalize_pickles(models_dir, final_step)
    stats: list[dict[str, Any]] = []
    for entry in entries:
        try:
            stats.append({**{k: v for k, v in entry.items() if k != "path"}, **read_vecnormalize_stats(entry["path"])})
        except Exception as exc:  # noqa: BLE001 - a bad pickle costs its own point only
            out["errors"].append(f"{entry['name']}: {type(exc).__name__}: {exc}")
    widths = {int(np.asarray(s["mean"]).size) for s in stats}
    if len(widths) > 1:
        out["errors"].append(f"pickles of different widths {sorted(widths)}: not compared")
        stats = []
    width = (
        widths.pop() if len(widths) == 1 else int(np.asarray((probe or {}).get("obs_mean", np.zeros((0, 0)))).shape[-1])
    )
    labels, label_source = observation_labels(model_id, width) if width else ([], "none")
    out["labels_source"] = label_source
    out["source"] = "VecNormalize pickles (float64)" if stats else None
    bank = None
    if probe is not None and "bank_raw_obs" in probe and "bank_labels" in probe:
        rows = [i for i, label in enumerate(probe["bank_labels"].tolist()) if str(label) == NORMALIZATION_BANK_ROW]
        if rows and probe["bank_raw_obs"].shape[-1] == width:
            bank = np.asarray(probe["bank_raw_obs"][rows[0]], dtype=np.float64)
    out["bank_row"] = NORMALIZATION_BANK_ROW if bank is not None else None
    final = next((s for s in stats if s["kind"] == "final"), None)
    reference = final or (stats[-1] if stats else None)
    peak = np.zeros(width) if stats else None
    previous_bank = None
    for index, s in enumerate(stats):
        eps = float(s["epsilon"])
        point: dict[str, Any] = {
            "name": s["name"],
            "kind": s["kind"],
            "timesteps": s["timesteps"],
            "count": s["count"],
            "epsilon": eps,
            "clip_obs": s["clip_obs"],
            "flat_dims": [labels[d] for d in np.flatnonzero(np.asarray(s["var"]) < FLAT_VARIANCE).tolist()],
        }
        if index > 0:
            before = stats[index - 1]
            shift = np.abs(_shift(s["mean"], before["mean"], before["var"], eps))
            scale = np.abs(_scale(s["var"], before["var"], eps))
            point.update(
                shift_prev_max=float(shift.max()),
                shift_prev_median=float(np.median(shift)),
                scale_prev_max=float(scale.max()),
                scale_prev_median=float(np.median(scale)),
                shift_prev_top=[
                    {"dim": labels[d], "shift": float(shift[d])} for d in np.argsort(-shift, kind="stable")[:3].tolist()
                ],
            )
            assert peak is not None
            peak = np.maximum(peak, shift)
        if reference is not None:
            shift_final = np.abs(_shift(s["mean"], reference["mean"], reference["var"], eps))
            scale_final = np.abs(_scale(s["var"], reference["var"], eps))
            point.update(shift_final_max=float(shift_final.max()), scale_final_max=float(scale_final.max()))
        if bank is not None:
            seen = np.clip((bank - s["mean"]) / np.sqrt(s["var"] + eps), -s["clip_obs"], s["clip_obs"])
            if previous_bank is not None:
                change = seen - previous_bank
                point.update(bank_change_inf=float(np.abs(change).max()), bank_change_l2=float(np.linalg.norm(change)))
            previous_bank = seen
        out["checkpoints"].append(point)
    if peak is not None and len(stats) > 1:
        out["most_drifting_dims"] = [
            {"dim": labels[d], "shift_prev_peak": float(peak[d])} for d in np.argsort(-peak, kind="stable")[:3].tolist()
        ]
    if probe is not None and "obs_mean" in probe and "obs_var" in probe and "timesteps" in probe:
        means, variances, steps = probe["obs_mean"], probe["obs_var"], probe["timesteps"]
        eps = float(reference["epsilon"]) if reference is not None else 1e-8
        if means.ndim == 2 and means.shape[0] == steps.size and means.shape[1] == width and steps.size:
            ref_mean = reference["mean"] if reference is not None else means[-1]
            ref_var = reference["var"] if reference is not None else variances[-1]
            dense = np.abs(_shift(means, ref_mean[None, :], ref_var[None, :], eps)).max(axis=1)
            checks = []
            for s in stats:
                hits = np.flatnonzero(steps == s["timesteps"]) if s["timesteps"] is not None else np.zeros(0, int)
                if hits.size:
                    row = int(hits[-1])
                    equal = bool(
                        np.array_equal(np.asarray(s["mean"], dtype=np.float32), means[row].astype(np.float32))
                        and np.array_equal(np.asarray(s["var"], dtype=np.float32), variances[row].astype(np.float32))
                    )
                    checks.append({"name": s["name"], "timesteps": s["timesteps"], "equal_float32": equal})
            out["probe"] = {
                "source": "policy_probe.npz obs_rms_mean / obs_rms_var (float32 casts, every PPO update)",
                "reference": "the final pickle"
                if final is not None
                else ("the last pickle" if stats else "its last row"),
                "epsilon": eps,
                "timesteps": steps,
                "shift_final_max": dense,
                "pickle_checks": checks,
                "pickle_checks_equal": sum(1 for c in checks if c["equal_float32"]),
            }
    if not stats and out["probe"] is None:
        out["why"] = "no VecNormalize pickle and no policy_probe.npz statistics"
    return out
