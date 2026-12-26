"""Population Stability Index (PSI) drift between train and live windows.

PSI compares the binned distribution of a live sample against a reference
(train) sample:

    PSI = sum_b (actual_b - expected_b) * ln(actual_b / expected_b)

The reference quantiles define the bin edges, so the metric is directional:
drift is measured against the training distribution. Values below 0.1 are
commonly treated as stable, 0.1–0.25 as moderate drift and above 0.25 as
significant drift.
"""

from __future__ import annotations

import bisect
import math
from collections.abc import Mapping, Sequence
from typing import Any

STABLE_THRESHOLD = 0.1
MODERATE_THRESHOLD = 0.25


def _clean(values: Sequence[float]) -> list[float]:
    cleaned: list[float] = []
    for value in values:
        try:
            number = float(value)
        except (TypeError, ValueError):
            continue
        if math.isfinite(number):
            cleaned.append(number)
    return cleaned


def _quantile_edges(values: Sequence[float], bins: int) -> list[float]:
    ordered = sorted(values)
    n = len(ordered)
    if n < 2:
        return []
    edges: list[float] = []
    for index in range(1, bins):
        position = (n - 1) * index / bins
        lower = int(math.floor(position))
        upper = min(lower + 1, n - 1)
        fraction = position - lower
        edges.append(ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction)
    return sorted(set(edges))


def _proportions(values: Sequence[float], edges: Sequence[float], epsilon: float) -> list[float]:
    counts = [0] * (len(edges) + 1)
    for value in values:
        counts[bisect.bisect_left(edges, value)] += 1
    total = float(len(values))
    return [max(count / total, epsilon) for count in counts]


def psi(
    expected: Sequence[float],
    actual: Sequence[float],
    *,
    bins: int = 10,
    epsilon: float = 1e-6,
) -> float | None:
    """Population Stability Index between a reference and a live window."""
    if bins < 1:
        raise ValueError("drift bins is below 1; pass an integer of at least 1")
    if epsilon <= 0.0:
        raise ValueError("epsilon is zero or negative; pass a small positive number")
    reference = _clean(expected)
    live = _clean(actual)
    if not reference or not live:
        return None

    if bins == 1:
        edges: list[float] = []
    else:
        edges = _quantile_edges(reference, bins)
        if not edges:
            # Constant reference: split at that value so a shifted live window
            # still yields a finite, large PSI rather than silently zero.
            edges = [reference[0]]
    p = _proportions(reference, edges, epsilon)
    q = _proportions(live, edges, epsilon)
    total = sum(
        (actual_share - expected_share) * math.log(actual_share / expected_share)
        for expected_share, actual_share in zip(p, q, strict=True)
    )
    return max(0.0, total)


population_stability_index = psi


def categorical_psi(
    expected: Mapping[str, float] | Sequence[str],
    actual: Mapping[str, float] | Sequence[str],
    *,
    epsilon: float = 1e-6,
) -> float | None:
    """PSI for categorical values or weighted category shares."""
    if epsilon <= 0.0:
        raise ValueError("epsilon is zero or negative; pass a small positive number")

    def _counts(sample: Mapping[str, float] | Sequence[str]) -> dict[str, float]:
        if isinstance(sample, Mapping):
            return {str(key): float(value) for key, value in sample.items() if float(value) > 0}
        counts: dict[str, float] = {}
        for value in sample:
            counts[str(value)] = counts.get(str(value), 0.0) + 1.0
        return counts

    expected_counts = _counts(expected)
    actual_counts = _counts(actual)
    expected_total = sum(expected_counts.values())
    actual_total = sum(actual_counts.values())
    if expected_total <= 0.0 or actual_total <= 0.0:
        return None
    categories = sorted(set(expected_counts) | set(actual_counts))
    total = 0.0
    for category in categories:
        p = max(expected_counts.get(category, 0.0) / expected_total, epsilon)
        q = max(actual_counts.get(category, 0.0) / actual_total, epsilon)
        total += (q - p) * math.log(q / p)
    return max(0.0, total)


def drift_status(
    value: float | None,
    *,
    moderate: float = STABLE_THRESHOLD,
    significant: float = MODERATE_THRESHOLD,
) -> str:
    if value is None:
        return "unknown"
    if value >= significant:
        return "significant"
    if value >= moderate:
        return "moderate"
    return "stable"


def drift_report(
    train: Sequence[Mapping[str, Any]] | Sequence[float],
    live: Sequence[Mapping[str, Any]] | Sequence[float],
    *,
    features: Sequence[str] | None = None,
    bins: int = 10,
    epsilon: float = 1e-6,
    moderate: float = STABLE_THRESHOLD,
    significant: float = MODERATE_THRESHOLD,
) -> dict[str, Any]:
    """PSI for one numeric window or for each numeric feature in row windows."""
    row_mode = bool(
        train and live and isinstance(train[0], Mapping) and isinstance(live[0], Mapping)
    )
    scores: dict[str, float | None] = {}
    if row_mode:
        train_rows = [row for row in train if isinstance(row, Mapping)]
        live_rows = [row for row in live if isinstance(row, Mapping)]
        if features is None:
            keys = sorted(set(train_rows[0]) & set(live_rows[0]))
            selected: list[str] = []
            for key in keys:
                if key in {"ts", "instrument_id", "symbol", "date"}:
                    continue
                sample = train_rows[0].get(key)
                if isinstance(sample, (int, float)) and not isinstance(sample, bool):
                    selected.append(key)
            features = selected
        for feature in features:
            train_values = [
                float(row[feature])
                for row in train_rows
                if isinstance(row.get(feature), (int, float))
                and not isinstance(row.get(feature), bool)
            ]
            live_values = [
                float(row[feature])
                for row in live_rows
                if isinstance(row.get(feature), (int, float))
                and not isinstance(row.get(feature), bool)
            ]
            scores[feature] = psi(train_values, live_values, bins=bins, epsilon=epsilon)
    else:
        numeric_train = [float(value) for value in train if isinstance(value, (int, float))]
        numeric_live = [float(value) for value in live if isinstance(value, (int, float))]
        feature = features[0] if features else "value"
        scores[feature] = psi(numeric_train, numeric_live, bins=bins, epsilon=epsilon)

    finite = [score for score in scores.values() if score is not None]
    maximum = max(finite) if finite else None
    status = drift_status(maximum, moderate=moderate, significant=significant)
    return {
        "features": scores,
        "max_psi": maximum,
        "status": status,
        "drifted": maximum is not None and maximum >= moderate,
        "thresholds": {"moderate": moderate, "significant": significant},
    }


__all__ = [
    "MODERATE_THRESHOLD",
    "STABLE_THRESHOLD",
    "categorical_psi",
    "drift_report",
    "drift_status",
    "population_stability_index",
    "psi",
]
