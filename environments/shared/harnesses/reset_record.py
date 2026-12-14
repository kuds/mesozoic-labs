"""Quantized environment reset-state capture shared by digest_snapshot and reset_golden."""

from __future__ import annotations

from typing import Any

import numpy as np

#: Decimal places kept when comparing float arrays (matching ``tests/reset_golden.py``
#: and ``policy_layer._portable_probe_values``).
QUANTIZATION_DECIMALS = 6


def quantize(values: Any) -> list[float]:
    """Round to :data:`QUANTIZATION_DECIMALS` as plain floats (JSON-portable)."""
    return [float(value) for value in np.round(np.asarray(values, dtype=np.float64), QUANTIZATION_DECIMALS).ravel()]


def quantize_rows(values: Any) -> list[list[float]]:
    """Round each row of a 2D array via :func:`quantize`."""
    array = np.asarray(values, dtype=np.float64)
    return [quantize(row) for row in array.reshape(array.shape[0], -1)]


def reset_record(env: Any) -> dict[str, Any]:
    """The exact-contract view of the state ``reset()`` just produced."""
    record: dict[str, Any] = {
        "qpos": quantize(env.data.qpos),
        "qvel": quantize(env.data.qvel),
    }
    starts = getattr(env, "_push_schedule_starts", None)
    if starts is not None:
        record["push_schedule_starts"] = [int(value) for value in np.asarray(starts).ravel()]
        record["push_schedule_directions"] = quantize_rows(env._push_schedule_directions)
    # PCG64 state: plain ints and strings, JSON-portable, position-exact.
    record["rng_state"] = env.np_random.bit_generator.state
    return record
