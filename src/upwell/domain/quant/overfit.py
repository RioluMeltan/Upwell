"""Probability of backtest overfitting (PBO) via CSCV.

``probability_of_backtest_overfitting`` implements combinatorially symmetric
cross-validation (Bailey, Borwein, López de Prado & Zhu, 2016): split the
return history into an even number of contiguous blocks, form every split of
those blocks into equal in-sample and out-of-sample halves, choose the
in-sample best trial, and measure how often that winner lands in the bottom
half out-of-sample. It is a companion to the deflated Sharpe in
``upwell.domain.quant.metrics``: DSR corrects a single winner for the number of
trials; PBO estimates the *rank instability* of the winner selection itself.

Input is a time-major matrix: outer sequence = observations, inner sequence =
trial returns (one column per configuration). A mapping of trial name to
return series is also accepted and transposed.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable, Mapping, Sequence


def _matrix(
    returns: Sequence[Sequence[float]] | Mapping[str, Sequence[float]],
) -> list[list[float]] | None:
    if isinstance(returns, Mapping):
        trials = [list(series) for series in returns.values()]
        if not trials:
            return None
        length = len(trials[0])
        if length == 0 or any(len(series) != length for series in trials):
            return None
        rows = [[float(trials[j][i]) for j in range(len(trials))] for i in range(length)]
    else:
        if not returns:
            return None
        width = len(returns[0])
        if width == 0 or any(len(row) != width for row in returns):
            return None
        rows = [[float(value) for value in row] for row in returns]
    # Drop observations with non-finite entries; every trial keeps alignment.
    return [row for row in rows if all(math.isfinite(value) for value in row)]


def _sharpe_stats(total: float, total_sq: float, count: int) -> float | None:
    if count < 2:
        return None
    mean = total / count
    variance = (total_sq - count * mean * mean) / (count - 1)
    scale = abs(total_sq) / count
    tolerance = 1e-12 * scale
    if variance <= tolerance or not math.isfinite(variance):
        return None
    return mean / math.sqrt(variance)


def probability_of_backtest_overfitting(
    returns: Sequence[Sequence[float]] | Mapping[str, Sequence[float]],
    *,
    n_splits: int = 16,
    maximize: bool = True,
    metric: Callable[[Sequence[float]], float | None] | None = None,
) -> float | None:
    """Return PBO in ``[0, 1]``, or ``None`` when the sample is degenerate.

    The default trial score is the per-period Sharpe ratio (annualisation is a
    positive constant and does not affect rankings). Each split uses the
    earliest ``(len(returns) // n_splits) * n_splits`` observations so every
    contiguous block has equal length.
    """
    if n_splits < 2 or n_splits % 2 != 0:
        raise ValueError("n_splits must be an even integer >= 2; pass 2, 4, 8, 16 or similar")

    rows = _matrix(returns)
    if rows is None:
        return None
    observations = len(rows)
    trials = len(rows[0]) if rows else 0
    if trials < 2 or observations < n_splits:
        return None

    block_size = observations // n_splits
    usable = block_size * n_splits
    rows = rows[:usable]
    half = n_splits // 2
    combo_length = block_size * half
    if combo_length < 2:
        return None

    # Pre-aggregate each block per trial so combos are O(n_splits * trials).
    chunk_sum = [[0.0] * trials for _ in range(n_splits)]
    chunk_sq = [[0.0] * trials for _ in range(n_splits)]
    chunk_series: list[list[list[float]]] = []
    for block in range(n_splits):
        block_rows = rows[block * block_size : (block + 1) * block_size]
        if metric is not None:
            chunk_series.append([[row[j] for row in block_rows] for j in range(trials)])
        for row in block_rows:
            for j, value in enumerate(row):
                chunk_sum[block][j] += value
                chunk_sq[block][j] += value * value

    overfit = 0
    total = 0
    chunk_indices = range(n_splits)
    for chosen in itertools.combinations(chunk_indices, half):
        chosen_set = set(chosen)
        complement = tuple(block for block in chunk_indices if block not in chosen_set)

        if metric is None:
            is_scores = [
                _sharpe_stats(
                    sum(chunk_sum[block][j] for block in chosen),
                    sum(chunk_sq[block][j] for block in chosen),
                    combo_length,
                )
                for j in range(trials)
            ]
            oos_scores = [
                _sharpe_stats(
                    sum(chunk_sum[block][j] for block in complement),
                    sum(chunk_sq[block][j] for block in complement),
                    combo_length,
                )
                for j in range(trials)
            ]
        else:
            is_scores = []
            oos_scores = []
            for j in range(trials):
                train_series = [v for block in chosen for v in chunk_series[block][j]]
                test_series = [v for block in complement for v in chunk_series[block][j]]
                is_scores.append(metric(train_series))
                oos_scores.append(metric(test_series))

        def _oriented(score: float | None) -> float:
            if score is None or not math.isfinite(score):
                return -math.inf
            return score if maximize else -score

        oriented_is = [_oriented(score) for score in is_scores]
        if all(value == -math.inf for value in oriented_is):
            continue
        best = max(range(trials), key=lambda j: oriented_is[j])
        oriented_oos = [_oriented(score) for score in oos_scores]
        chosen_score = oriented_oos[best]
        if chosen_score == -math.inf:
            rank = 1.0
        else:
            less = sum(
                1 for j, score in enumerate(oriented_oos) if j != best and score < chosen_score
            )
            equal = sum(
                1 for j, score in enumerate(oriented_oos) if j != best and score == chosen_score
            )
            rank = 1.0 + less + 0.5 * equal
        omega = rank / (trials + 1.0)
        # logit(omega); omega=0.5 is the median, so lambda < 0 is overfit.
        logit = math.log(omega / (1.0 - omega))
        total += 1
        if logit < 0.0:
            overfit += 1

    if total == 0:
        return None
    return overfit / total


pbo = probability_of_backtest_overfitting


def pbo_from_series(
    trials: Mapping[str, Sequence[float]],
    *,
    n_splits: int = 16,
    maximize: bool = True,
    metric: Callable[[Sequence[float]], float | None] | None = None,
) -> float | None:
    """Convenience wrapper for a mapping of ``{trial_name: return_series}``."""
    return probability_of_backtest_overfitting(
        trials,
        n_splits=n_splits,
        maximize=maximize,
        metric=metric,
    )


__all__ = ["pbo", "pbo_from_series", "probability_of_backtest_overfitting"]
