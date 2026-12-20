"""One control step's per-foot centre of pressure, for the T. rex's opt-in CoP band.

The hold judge's K2b statistic is each foot's whole-foot centre of
pressure (``<label>_foot_cop_fore_aft``): every floor contact of the limb, on
every physics substep, in the sole frame of its own substep, force-weighted,
in span half-lengths (``gait/pad_telemetry.py``).  Only
:class:`environments.shared.gait.recorder.SubstepContactRecorder` computes
it, per episode, after the fact.  :class:`StepFootCop` computes the same
reading for ONE control step, inside the env, so a reward can price it.  It
runs the recorder's arithmetic in one fused pass per step (the recorder's
reduction functions, run per step and per foot, cost +0.62 ms a step in
small numpy calls; decision D-D40's throughput item 3b):

* the hot path copies the rows the recorder's hook copies (the contact geom
  pairs and points, and the geoms' poses), once per substep, from the env's
  ``_accumulate_substep`` slot (``BaseDinoEnv.step`` calls it right after
  the probe hook the recorder owns, so both read the same ``data``).  The
  single-row force decoder gathers at each substep and masks invalid
  addresses once per step. Other contacts go through :func:`.reduction.decode_normal_forces`.
  The returned readings own their data independently of the reusable buffers.
* :meth:`StepFootCop.reading` reduces the step for both feet at once.  Each
  contact's foot, sole and support column come from tables that the
  recorder's classification (:func:`.reduction.classify_floor_contacts`)
  filled for every geom pair when the reader was built.  Each contact's
  coordinate in the sole frame of its own substep is the recorder's
  expression (the same ``einsum``, the same operations in the same order),
  and ``np.bincount`` sums each foot's contacts in the recorder's order
  (substep, then contact), so every sum is the recorder's sequential sum.
  The load rule (:data:`.reduction.COP_LOAD_N`), the contact threshold and
  the normalization and loaded rule (:func:`.reduction.normalized_foot_cop`)
  are the shared ones.  So each foot's whole-foot CoP and pad CoP equal the
  recorder's trace for that step byte for byte
  (``tests/test_anatomical_stance_cop_band.py`` pins it on recorded
  rollouts, and against the shared reduction on synthetic contacts that
  straddle its thresholds).

It reads ``model`` and ``data`` and never writes them: a trajectory with it
is bit-identical to one without.

Layering: this module and everything it imports sit in
:mod:`environments.shared.floor_contact`, outside the gait package, so the
T. rex env imports it without breaking the rule that no species env module
imports ``gait``; the env builds the reader's morphology from its own
``FOOT_SUPPORT``, not through ``species_registry``, so it loads no ``gait``
module at run time either.  The env imports it only inside the method that
builds the band's reader, and only when the band is on, so an env with the
band off never loads it.  A reward that reads this code depends on
measurement code that no task fingerprint hashes: a later change to it, or
to the shared reduction, would change the reward, so the band's tests pin a
band-on rollout's readings (the golden).  The band's design and build are
recorded in docs/investigations/TREX_STANCE_SYMMETRY_AND_FOOT_2026_10.md §20.2 and §21.1.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from .morphology import Morphology
from .reduction import (
    CONTACT_THRESHOLD_N,
    COP_LOAD_N,
    classify_floor_contacts,
    decode_normal_forces,
    decode_settings,
    normalized_foot_cop,
    support_span_scale,
)


@dataclass(frozen=True)
class StepCopReading:
    """One control step, per foot in ``Morphology.feet`` order (all arrays (F,)).

    ``foot_cop`` is the whole-foot CoP in span half-lengths (-1 heel line, +1
    toe line), NaN when the limb carries no force; ``foot_loaded`` is the
    gate's loaded rule (a finite ``foot_cop`` and more than
    ``CONTACT_THRESHOLD_N`` on some substep).  ``pad_cop`` is the sole
    (pad) CoP along its forward axis in pad half-lengths
    (``EpisodeTrace.sole_cop[..., 0]``), NaN when the sole carries no force;
    ``pad_loaded`` the pad rail's rule (a finite ``pad_cop`` and a sole
    contact above ``CONTACT_THRESHOLD_N`` on some substep).
    ``leg_force_mean`` / ``leg_force_max`` are the limb's floor force over
    the step's substeps (``EpisodeTrace.leg_floor_mean`` / ``leg_floor_max``),
    ``digit_share`` the step's digit floor force over the limb's (NaN when the
    limb carries nothing), and ``substeps`` how many substeps were reduced
    (``frame_skip`` in a step, 1 for a state read outside one).
    """

    foot_cop: np.ndarray
    foot_loaded: np.ndarray
    pad_cop: np.ndarray
    pad_loaded: np.ndarray
    leg_force_mean: np.ndarray
    leg_force_max: np.ndarray
    digit_share: np.ndarray
    substeps: int


class StepFootCop:
    """Per-substep copies of the floor contacts of one control step, reduced as the recorder reduces them.

    Usage (the T. rex env): ``record(model, data, step, substep)`` after
    every physics substep, with ``step`` the control step the substep belongs
    to (the env's ``_step_count + 1`` during ``step()``); ``reading(step,
    model, data)`` in the reward.  A reading asked for any other step (a
    state scored outside ``step()``: after ``reset``, or a hand-posed state)
    reduces the current ``data`` as one substep.
    """

    def __init__(self, env: Any, morphology: Morphology) -> None:
        unwrapped = getattr(env, "unwrapped", env)
        self._morphology = morphology
        feet = morphology.feet
        n_feet = morphology.n_feet
        n_support = len(morphology.support_geom_ids)
        model = unwrapped.model
        self._n_feet = n_feet
        self._n_support = n_support
        # Every geom pair, classified once by the recorder's rule: a leg's floor contact maps to its foot, a sole's
        # to its foot again in the sole table, a support geom's to its column; anything else to the last bin of
        # each table (n_feet, n_support), which the reduction drops.
        n_geom = len(morphology.is_floor)
        pairs = np.stack(np.divmod(np.arange(n_geom * n_geom, dtype=np.int64), n_geom), axis=1)
        other, _on_floor, foot, leg_on_floor = classify_floor_contacts(morphology, pairs)
        sole_of_foot = np.array([spec.sole_geom for spec in feet] + [-2])  # as the recorder: foot -1 -> -2
        on_sole = leg_on_floor & (other == sole_of_foot[foot])
        support_index = np.where(leg_on_floor, morphology.geom_support[other], -1)
        self._n_geom = n_geom
        pair_foot = np.where(leg_on_floor, foot, n_feet)
        pair_sole = np.where(on_sole, foot, n_feet)
        pair_support = np.where(support_index >= 0, support_index, n_support)
        # Per foot, then the dropped bin: the geom whose substep pose frames its contacts (as the recorder, a foot
        # without a sole samples geom 0), its signed forward axis, its ankle and its pad's half length on that axis.
        frame_geom = np.array([max(spec.sole_geom, 0) for spec in feet] + [0], dtype=np.int64)
        self._forward_axis = np.array([spec.sole_forward_axis for spec in feet] + [0], dtype=np.int64)
        self._forward_sign = np.array([spec.sole_forward_sign for spec in feet] + [1.0], dtype=np.float64)
        forward = {(int(spec.sole_forward_axis), float(spec.sole_forward_sign)) for spec in feet}
        self._forward = forward.pop() if len(forward) == 1 else None
        self._ankle_forward = np.array([spec.ankle_forward_m for spec in feet] + [0.0], dtype=np.float64)
        self._half_forward = np.array(
            [
                np.asarray(model.geom_size[spec.sole_geom], dtype=np.float64)[spec.sole_forward_axis]
                if spec.sole_geom >= 0
                else 1.0
                for spec in feet
            ]
            + [1.0]
        )
        spans = [[spec.heel_line_m, spec.toe_line_m] for spec in feet]
        self._support_span = np.array(spans, dtype=np.float64).reshape(-1, 2)
        self._span_scale = support_span_scale(self._support_span)
        # Each foot's digits: its registered support geoms other than its sole (pad_telemetry's digit share).
        support_foot = np.asarray(morphology.support_geom_foot, dtype=np.int64)
        support_ids = np.asarray(morphology.support_geom_ids, dtype=np.int64)
        digit_mask = np.zeros((n_feet, len(support_ids)), dtype=bool)
        for index, spec in enumerate(feet):
            digit_mask[index] = (support_foot == index) & (support_ids != spec.sole_geom)
        self._digit_weights = digit_mask.astype(np.float64)
        # Every geom's pose at each substep of the step (one copy each, cheaper than gathering the soles).
        substeps = max(int(getattr(unwrapped, "frame_skip", 1)), 1)
        self._xpos = np.zeros((substeps, n_geom, 3))
        self._xmat = np.zeros((substeps, n_geom, 9))

        # Fold the substep into each pair's index. The pose and force bins are
        # fixed by geometry, even though the contacts change on every step.
        def by_substep(indices: np.ndarray, stride: int) -> np.ndarray:
            return np.asarray(indices + np.arange(substeps)[:, None] * stride).ravel()

        self._frame = by_substep(frame_geom[pair_foot], n_geom)
        self._leg_bins = by_substep(pair_foot, n_feet + 1)
        self._support_bins = by_substep(pair_support, n_support + 1)
        self._pair_foot = np.tile(pair_foot, substeps)
        self._pair_sole = np.tile(pair_sole, substeps)
        self._pair_stride = n_geom * n_geom
        # Initial estimate only. A later substep can grow the current record.
        capacity = 16 * substeps
        self._geoms = np.zeros((capacity, 2), dtype=np.int64)
        self._points = np.zeros((capacity, 3))
        self._normal = np.zeros(capacity)
        self._address = np.zeros(capacity, dtype=np.int64)
        self._pair_offset = np.zeros(capacity, dtype=np.int64)
        self._decoded_model: Any = None
        self._elliptic = False
        self._edge_offsets: np.ndarray | None = None
        self._single_row = False
        self._step = -1
        self._reset_rows()

    @property
    def morphology(self) -> Morphology:
        return self._morphology

    def _reset_rows(self) -> None:
        self._used = 0
        self._substeps = 0

    def _grow(self, end: int) -> None:
        def expand(array: np.ndarray) -> np.ndarray:
            result = np.zeros((max(end, 2 * len(array)), *array.shape[1:]), dtype=array.dtype)
            result[: self._used] = array[: self._used]
            return result

        self._geoms = expand(self._geoms)
        self._points = expand(self._points)
        self._normal = expand(self._normal)
        self._address = expand(self._address)
        self._pair_offset = expand(self._pair_offset)

    def _copy(self, model: Any, data: Any) -> None:
        """One substep's rows: what ``SubstepContactRecorder._hook`` copies, and the normal-force decode's gather."""
        if model is not self._decoded_model:
            self._decoded_model = model
            self._elliptic, self._edge_offsets = decode_settings(model)
            # One constraint row per contact (an elliptic cone, condim 1): no offsets to add, no rows to sum.
            self._single_row = self._edge_offsets is not None and self._edge_offsets.size == 1
        substep = self._substeps
        if substep == len(self._xpos):
            raise ValueError(f"substep {substep} exceeds the reader's frame_skip ({len(self._xpos)})")
        ncon = int(data.ncon)
        if ncon:
            end = self._used + ncon
            if end > len(self._geoms):
                self._grow(end)
            rows = slice(self._used, end)
            contact = data.contact
            self._geoms[rows] = contact.geom
            self._points[rows] = contact.pos
            self._pair_offset[rows] = substep * self._pair_stride
            if self._single_row:
                address = contact.efc_address
                self._address[rows] = address
                forces = data.efc_force
                if forces.size:
                    forces.take(address, mode="clip", out=self._normal[rows])
                else:
                    self._normal[rows] = 0
            else:
                self._normal[rows] = decode_normal_forces(
                    contact, data.efc_force, elliptic=self._elliptic, edge_offsets=self._edge_offsets
                )
            self._used = end
            self._xpos[substep] = data.geom_xpos
            self._xmat[substep] = data.geom_xmat
        self._substeps += 1

    def record(self, model: Any, data: Any, step: int, substep: int) -> None:
        """Copy physics substep ``substep`` (0 first) of control step ``step``; substep 0 starts a new record."""
        if substep == 0:
            self._reset_rows()
            self._step = int(step)
        elif step != self._step:
            raise ValueError(f"substep {substep} of step {step} arrived inside the record of step {self._step}")
        self._copy(model, data)

    def forget(self) -> None:
        """Drop the record (the env's state was changed out of band): the next reading reads the current data."""
        self._reset_rows()
        self._step = -1

    def reading(self, step: int, model: Any, data: Any) -> StepCopReading:
        """The reading of control step ``step`` when it was recorded; else the current ``data`` as one substep."""
        if step == self._step and self._substeps:
            return self._reduce()
        self._reset_rows()
        self._step = -1
        self._copy(model, data)
        try:
            return self._reduce()
        finally:
            self._reset_rows()

    def _reduce(self) -> StepCopReading:
        """The recorder's reduction (``SubstepContactRecorder._reduce``) of the recorded substeps, as one step."""
        n_feet = self._n_feet
        n_support = self._n_support
        substeps = self._substeps
        end = self._used
        if not end:
            foot_cop, pad_cop, digit_share = np.full((3, n_feet), np.nan)
            foot_loaded, pad_loaded = np.zeros((2, n_feet), dtype=bool)
            # An empty bincount, as in the episode recorder, has an integer peak.
            total = np.zeros(n_feet)
            peak = np.zeros(n_feet, dtype=np.intp)
            return StepCopReading(foot_cop, foot_loaded, pad_cop, pad_loaded, total, peak, digit_share, substeps)
        geoms = self._geoms[:end]
        points = self._points[:end]
        normal = self._normal[:end]
        if self._single_row:
            # A negative constraint address means no force, even when take clipped it to row zero.
            normal[self._address[:end] < 0] = 0.0
        pair = self._pair_offset[:end] + geoms[:, 0] * self._n_geom + geoms[:, 1]
        foot = self._pair_foot[pair]
        sole = self._pair_sole[pair]
        # Each contact in the sole frame of its own substep, along its foot's signed forward axis (the recorder's
        # sole_cop_steps and whole_foot_cop_steps, for both feet at once).
        frame = self._frame[pair]
        rotation = self._xmat.reshape(-1, 9).take(frame, axis=0).reshape(-1, 3, 3)
        relative = points - self._xpos.reshape(-1, 3).take(frame, axis=0)
        local = np.einsum("nji,nj->ni", rotation, relative)
        if self._forward is not None:  # every foot reads the same signed axis
            axis, sign = self._forward
            forward = local[:, axis]
            if sign != 1:
                forward *= sign
        else:
            forward = self._forward_sign[foot] * local[np.arange(len(foot)), self._forward_axis[foot]]
        ahead = forward - self._ankle_forward[foot]  # m ahead of the ankle axis (EpisodeTrace.foot_cop)
        fore = forward / self._half_forward[foot]  # pad half-lengths (EpisodeTrace.sole_cop[..., 0])
        bins = n_feet + 1
        weight_sum = np.bincount(foot, normal, bins)[:n_feet]
        weighted = np.bincount(foot, normal * ahead, bins)[:n_feet]
        pad_sum = np.bincount(sole, normal, bins)[:n_feet]
        pad_weighted = np.bincount(sole, normal * fore, bins)[:n_feet]
        # Mask only these temporary denominators. An absent ankle is NaN
        # already in ahead, and the shared span check still applies.
        weight_sum[weight_sum <= COP_LOAD_N] = np.nan
        pad_sum[pad_sum <= COP_LOAD_N] = np.nan
        foot_cop_m = weighted / weight_sum
        pad_cop = pad_weighted / pad_sum
        # The limb's floor force at each substep (EpisodeTrace.leg_floor_max and _mean, the mean as np.mean takes it).
        leg = np.bincount(self._leg_bins[pair], normal, substeps * bins)
        leg = leg.reshape(substeps, bins)[:, :n_feet]
        leg_force_max = leg.max(axis=0)
        leg_force_mean = np.add.reduce(leg, axis=0) / substeps
        _spanned, foot_cop, foot_loaded = normalized_foot_cop(
            foot_cop_m, leg_force_max, self._support_span, scale=self._span_scale
        )
        # pad_telemetry._gate_cop_per_foot's loaded rule: a finite CoP and a sole contact above the threshold.
        sole_contact = np.bincount(sole, normal > CONTACT_THRESHOLD_N, bins)[:n_feet] > 0
        pad_loaded = np.isfinite(pad_cop) & sole_contact
        if n_support:
            # The digits' floor force (EpisodeTrace.support_floor_mean, summed over each foot's digits).
            columns = n_support + 1
            support_index = self._support_bins[pair]
            support = np.bincount(support_index, normal, substeps * columns)
            support_mean = np.add.reduce(support.reshape(substeps, columns)[:, :n_support], axis=0) / substeps
            digits = self._digit_weights @ support_mean
        else:
            digits = np.zeros(n_feet)
        digit_share = digits / np.where(leg_force_mean > 0, leg_force_mean, np.nan)
        return StepCopReading(
            foot_cop=foot_cop,
            foot_loaded=foot_loaded,
            pad_cop=pad_cop,
            pad_loaded=pad_loaded,
            leg_force_mean=leg_force_mean,
            leg_force_max=leg_force_max,
            digit_share=digit_share,
            substeps=substeps,
        )
