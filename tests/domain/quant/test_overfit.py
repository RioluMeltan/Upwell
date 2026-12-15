"""PBO (CSCV) on known synthetic matrices: stable winners, in-sample traps, noise."""

from __future__ import annotations

import math
import random

import pytest

from upwell.domain.quant.overfit import (
    pbo,
    pbo_from_series,
    probability_of_backtest_overfitting,
)


def test_dominant_strategy_has_zero_overfitting() -> None:
    edge = [0.01, 0.011] * 24
    noise_a = [0.001, -0.001] * 24
    noise_b = [0.0, 0.0, 0.0005, -0.0005] * 12
    matrix = [[edge[i], noise_a[i], noise_b[i]] for i in range(len(edge))]
    value = probability_of_backtest_overfitting(matrix, n_splits=8)
    assert value == pytest.approx(0.0)
    assert pbo(matrix, n_splits=8) == value


def test_reversed_blocks_are_maximally_overfit() -> None:
    # Each trial is great in one half and terrible in the other: every split's
    # in-sample winner is the out-of-sample loser.
    positive = [0.02, 0.021, 0.019, 0.02]
    negative = [-0.02, -0.019, -0.021, -0.02]
    trial_a = positive + negative
    trial_b = negative + positive
    matrix = [[trial_a[i], trial_b[i]] for i in range(len(trial_a))]
    value = probability_of_backtest_overfitting(matrix, n_splits=2)
    assert value == pytest.approx(1.0)
    assert math.isfinite(value)


def test_pure_noise_is_finite_and_near_one_half() -> None:
    rng = random.Random(20261215)
    observations = 240
    trials = 12
    matrix = [[rng.gauss(0.0, 0.01) for _ in range(trials)] for _ in range(observations)]
    value = probability_of_backtest_overfitting(matrix, n_splits=8)
    assert value is not None
    assert math.isfinite(value)
    assert 0.15 <= value <= 0.85
    assert value == probability_of_backtest_overfitting(matrix, n_splits=8)


def test_mapping_of_named_trial_series_matches_matrix() -> None:
    rng = random.Random(7)
    series = {f"trial_{index}": [rng.gauss(0.0, 0.01) for _ in range(96)] for index in range(5)}
    from_mapping = pbo_from_series(series, n_splits=8)
    matrix = [[series[name][i] for name in sorted(series)] for i in range(96)]
    assert from_mapping == pytest.approx(probability_of_backtest_overfitting(matrix, n_splits=8))


def test_degenerate_inputs_return_none_and_bad_splits_raise() -> None:
    assert probability_of_backtest_overfitting([]) is None
    assert probability_of_backtest_overfitting([[0.01, 0.02]] * 32) is None  # 1 trial
    assert probability_of_backtest_overfitting([[0.01, 0.02]] * 4, n_splits=16) is None
    with pytest.raises(ValueError, match="even"):
        probability_of_backtest_overfitting([[0.01, 0.02]] * 32, n_splits=3)
    with pytest.raises(ValueError, match="even"):
        probability_of_backtest_overfitting([[0.01, 0.02]] * 32, n_splits=0)
