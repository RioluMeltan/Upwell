"""Vectorised numpy implementation of the rolling mean/std kernel."""

from __future__ import annotations

from typing import Any

from upwell._optional import require


def rolling_mean_std(x: Any, window: int) -> tuple[Any, Any]:
    numpy = require("numpy", extra="data")
    if window < 1:
        raise ValueError("window is below 1; pass an integer of at least 1")
    values = numpy.ascontiguousarray(x, dtype=numpy.float64)
    if values.ndim != 1:
        raise ValueError(
            "kernel input has the wrong shape or dtype; pass a contiguous 1-D float64 array"
        )
    count = int(values.size)
    means = numpy.full(count, numpy.nan, dtype=numpy.float64)
    stds = numpy.full(count, numpy.nan, dtype=numpy.float64)
    if window > count:
        return means, stds
    windows = numpy.lib.stride_tricks.sliding_window_view(values, window)
    valid = numpy.all(numpy.isfinite(windows), axis=1)
    with numpy.errstate(all="ignore"):
        window_means = numpy.mean(windows, axis=1)
        window_stds = numpy.std(windows, axis=1)
    means[window - 1 :] = numpy.where(valid, window_means, numpy.nan)
    stds[window - 1 :] = numpy.where(valid, window_stds, numpy.nan)
    return means, stds
