"""Shared actuator force-bound and scripted gait excitation helpers.

Used by both ``environments/shared/scripts/actuator_saturation_report.py`` and
the per-species actuator-bound test suites (re-exported via
``environments/shared/tests/actuator_bounds_helpers.py``).
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Literal

import mujoco
import numpy as np

CLIP_EPS = 0.999
GAIT_HZ = 2.5
GAIT_AMPLITUDE = 0.8

#: Quadruped diagonal-pair trot, by the morphology's foot label: FR+RL in phase, FL+RR antiphase.
QUADRUPED_TROT_PHASES = {"fr": 0.0, "rl": 0.0, "fl": float(np.pi), "rr": float(np.pi)}
#: Biped alternation, by the morphology's foot side: right in phase, left antiphase.
BIPED_PHASES = {"R": 0.0, "L": float(np.pi)}
#: Non-leg actuators get this fraction of the leg amplitude, in phase with the right (front-right) leg.
NON_LEG_AMPLITUDE = 0.4


def position_actuator_ids(model: Any) -> list[int]:
    """IDs of position servos (gaintype fixed, biastype affine) with kp > 0."""
    ids = []
    for i in range(model.nu):
        kp = model.actuator_gainprm[i, 0]
        # Motors (e.g. the Triceratops' torque motors) have gainprm[0] == gear and no position bias.
        if model.actuator_biasprm[i, 1] < 0 and kp > 0:
            ids.append(i)
    return ids


def leg_phases(model: Any, morphology: Any) -> np.ndarray:
    """(nu,) each actuator's gait phase from the model's :class:`~.gait.morphology.Morphology`; NaN off the legs.

    An actuator is on a leg when its transmission is a joint of one of a
    foot's ``leg_bodies``.  Four feet trot by foot label
    (:data:`QUADRUPED_TROT_PHASES`: ``fr``/``fl``/``rr``/``rl``, fore/hind
    and side); two feet alternate by side (:data:`BIPED_PHASES`).  This reads
    the limbs off the plant, so it needs no naming convention: the
    ``left_*``/``right_*`` robot servos and the Triceratops'
    ``left_fore_*``/``right_hind_*`` motors phase like the ``r_``/``fr_``
    models, whose phases it reproduces exactly.
    """
    feet = tuple(morphology.feet)
    phases = np.full(model.nu, np.nan)
    for i in range(model.nu):
        if model.actuator_trntype[i] != mujoco.mjtTrn.mjTRN_JOINT:
            continue
        body = int(model.jnt_bodyid[model.actuator_trnid[i, 0]])
        for foot in feet:
            if body in foot.leg_bodies:
                if len(feet) == 4:
                    phases[i] = QUADRUPED_TROT_PHASES[foot.label]
                elif len(feet) == 2:
                    phases[i] = BIPED_PHASES[foot.side]
                else:
                    raise ValueError(f"no scripted gait for a model with {len(feet)} feet")
                break
    return phases


def model_id_of(env: Any) -> Any:
    """The manifest model whose env class *env* (wrappers looked through) is an instance of exactly; ``None`` otherwise."""
    from .species_names import model_ids
    from .species_registry import env_class

    cls = type(getattr(env, "unwrapped", env))
    for model_id in model_ids():
        if env_class(model_id) is cls:
            return model_id
    return None


def env_leg_phases(env: Any, model_id: Any = None) -> np.ndarray:
    """:func:`leg_phases` of *env*'s model, its :class:`Morphology` read off the env (*model_id* found from its class)."""
    from .gait.morphology import Morphology

    model_id = model_id if model_id is not None else model_id_of(env)
    if model_id is None:
        raise ValueError(f"{type(env).__name__} is no manifest model's env: pass its model_id")
    unwrapped = getattr(env, "unwrapped", env)
    return leg_phases(unwrapped.model, Morphology.from_env(unwrapped, model_id))


def home_controls(model: Any) -> np.ndarray:
    """(nu,) the controls the excitation swings about: the ``home`` keyframe's (else keyframe 0's).

    A model with no keyframe swings about its ctrlrange midpoints.  The home
    control is where the plant stands, so the swing measures the headroom the
    standing animal has; the midpoint can sit up to 0.89 of the half-range away
    from it (the Compsognathus).
    """
    lo = model.actuator_ctrlrange[:, 0]
    hi = model.actuator_ctrlrange[:, 1]
    if not model.nkey:
        return np.asarray((lo + hi) / 2, dtype=np.float64)
    key = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, "home")
    return np.asarray(model.key_ctrl[key if key >= 0 else 0], dtype=np.float64).copy()


def gait_commands(
    model: Any, t: int, phases: np.ndarray, hz: float = GAIT_HZ, amplitude: float = GAIT_AMPLITUDE
) -> np.ndarray:
    """Scripted sinusoidal gait ctrl vector at step ``t``, about the home controls (:func:`home_controls`).

    Leg actuators (a finite entry of *phases*, :func:`leg_phases`) run
    sinusoids of *amplitude* times the ctrlrange half-span, alternating/trot;
    everything else gets a :data:`NON_LEG_AMPLITUDE` wiggle.  A swing past a
    ctrlrange end is held at that end (as MuJoCo clamps a limited control).
    """
    lo = model.actuator_ctrlrange[:, 0]
    hi = model.actuator_ctrlrange[:, 1]
    amp = (hi - lo) / 2
    centre = home_controls(model)
    phase = 2 * np.pi * hz * t * model.opt.timestep
    ctrl = centre.copy()
    for i in range(model.nu):
        leg = float(phases[i])
        s = np.sin(phase + leg) if np.isfinite(leg) else NON_LEG_AMPLITUDE * np.sin(phase)
        ctrl[i] = centre[i] + amplitude * amp[i] * s
    return np.asarray(np.clip(ctrl, lo, hi))


def at_cap(model: Any, data: Any) -> np.ndarray:
    """(nu,) whether each actuator is at its cap this step.

    A force-limited actuator is at its cap when ``|actuator_force| >=
    CLIP_EPS * forcerange``.  An actuator with no force limit (a torque
    motor, whose force is its command times its gear) is at its cap when its
    command is: ``|ctrl|`` normalized to its ctrlrange half-span ``>=
    CLIP_EPS`` (``examples/triceratops_horridus/check_anatomy.py``'s
    ``|ctrl| > 0.999`` on a [-1, 1] range).
    """
    fr = model.actuator_forcerange[:, 1]
    force_capped: np.ndarray = np.abs(data.actuator_force) >= CLIP_EPS * np.maximum(fr, 1e-9)
    limited = model.actuator_forcelimited.astype(bool)
    if limited.all():
        return force_capped
    lo, hi = model.actuator_ctrlrange[:, 0], model.actuator_ctrlrange[:, 1]
    half = np.maximum((hi - lo) / 2, 1e-12)
    ctrl_capped = np.abs(data.ctrl - (lo + hi) / 2) / half >= CLIP_EPS
    out: np.ndarray = np.where(limited, force_capped, ctrl_capped)
    return out


def excite(
    model: Any,
    data: Any,
    steps: int,
    *,
    phases: np.ndarray | None,
    hz: float = GAIT_HZ,
    amplitude: float = GAIT_AMPLITUDE,
    observe: Callable[[Any, Any], None] | None = None,
) -> np.ndarray:
    """(steps, nu) :func:`at_cap` after each step of the already-reset *data*: the one force-cap core.

    *phases* ``None`` keeps the controls *data* holds (the home-control
    settle); otherwise the scripted gait (:func:`gait_commands`) drives every
    step.  *observe* is called with ``(model, data)`` after each step.  Both
    :func:`measure_clip_fractions` (the CI pins) and the plant report run it.
    """
    hits = np.zeros((steps, model.nu), dtype=bool)
    for t in range(steps):
        if phases is not None:
            data.ctrl[:] = gait_commands(model, t, phases, hz=hz, amplitude=amplitude)
        mujoco.mj_step(model, data)
        hits[t] = at_cap(model, data)
        if observe is not None:
            observe(model, data)
    return hits


def measure_clip_fractions(
    env: Any,
    mode: Literal["home_control", "gait"],
    steps: int,
    hz: float = GAIT_HZ,
    amplitude: float = GAIT_AMPLITUDE,
) -> np.ndarray:
    """Per-actuator fraction of ``steps`` spent at the forcerange cap.

    ``mode="home_control"`` retains the XML home-keyframe controls;
    ``mode="gait"`` drives the scripted gait, phased by the env's
    :class:`Morphology` (:func:`env_leg_phases`).  The env is reset with
    seed 0 first.
    """
    if mode not in {"home_control", "gait"}:
        raise ValueError(f"unknown saturation mode {mode!r}")
    phases = env_leg_phases(env) if mode == "gait" else None
    env.reset(seed=0)
    hits = excite(env.model, env.data, steps, phases=phases, hz=hz, amplitude=amplitude)
    fractions: np.ndarray = hits.sum(axis=0, dtype=np.float64) / steps
    return fractions


def clip_fraction(frac: np.ndarray, model: Any, name: str) -> Any:
    """Clip fraction for a named actuator from a measure_clip_fractions result."""
    i = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, name)
    return frac[i]
