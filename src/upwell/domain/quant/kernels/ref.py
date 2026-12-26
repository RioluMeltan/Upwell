"""Pure-Python definition of rolling mean/std; the parity reference."""

from __future__ import annotations

import math
from collections.abc import Sequence


def rolling_mean_std(
    x: Sequence[float],
    window: int,
) -> tuple[list[float], list[float]]:
    """Rolling population mean and standard deviation with strict finite windows.

    Warm-up positions (before ``window - 1``) are NaN. If any value inside a
    window is non-finite, that window's mean and std are NaN.
    """
    if window < 1:
        raise ValueError("window is below 1; pass an integer of at least 1")
    count = len(x)
    means = [math.nan] * count
    stds = [math.nan] * count
    if window > count:
        return means, stds
    for index in range(window - 1, count):
        start = index - window + 1
        total = 0.0
        valid = True
        for offset in range(start, index + 1):
            value = float(x[offset])
            if not math.isfinite(value):
                valid = False
                break
            total += value
        if not valid:
            continue
        mean = total / window
        squared = 0.0
        for offset in range(start, index + 1):
            diff = float(x[offset]) - mean
            squared += diff * diff
        means[index] = mean
        stds[index] = math.sqrt(squared / window)
    return means, stds
