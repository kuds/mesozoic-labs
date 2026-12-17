"""Per-episode comparisons shared by the hold and command tracking gates."""

import math


def threshold_failure(key: str, metric: str, direction: str, value: float, bar: float) -> str | None:
    """The reason *value* fails the bar, or ``None`` when it holds (NaN never holds)."""
    if not math.isfinite(value):
        return f"{key}: {metric} is unmeasured ({value!r})"
    if direction == "min" and value < bar:
        return f"{key}: {metric} {value:.6g} < {bar:.6g}"
    if direction == "max" and value > bar:
        return f"{key}: {metric} {value:.6g} > {bar:.6g}"
    return None
