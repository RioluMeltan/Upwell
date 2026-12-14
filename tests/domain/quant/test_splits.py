"""Purged K-fold and walk-forward splits keep the label horizon out of training."""

from __future__ import annotations

import pytest

from upwell.domain.quant.splits import purged_kfold, walk_forward_splits


def test_every_sample_is_tested_exactly_once() -> None:
    seen: list[int] = []
    for fold in purged_kfold(100, n_splits=5, horizon=2, embargo=1):
        seen.extend(fold.test)
    assert sorted(seen) == list(range(100))


def test_train_never_overlaps_test_and_keeps_the_purge_gap() -> None:
    horizon, embargo = 3, 2
    for fold in purged_kfold(50, n_splits=5, horizon=horizon, embargo=embargo):
        start, end = fold.test[0], fold.test[-1]
        assert set(fold.train).isdisjoint(fold.test)
        assert all(index < start - horizon or index > end + embargo for index in fold.train)


def test_embargo_adds_a_gap_after_the_test_fold() -> None:
    with_embargo = purged_kfold(50, n_splits=5, horizon=1, embargo=4)[1]
    without = purged_kfold(50, n_splits=5, horizon=1, embargo=0)[1]
    assert len(with_embargo.train) < len(without.train)


def test_walk_forward_trains_only_on_the_past() -> None:
    folds = list(walk_forward_splits(100, n_splits=4))
    assert len(folds) == 4
    for fold in folds:
        assert max(fold.train) < min(fold.test)


def test_bad_split_parameters_are_refused() -> None:
    with pytest.raises(ValueError):
        purged_kfold(10, n_splits=1)
    with pytest.raises(ValueError):
        purged_kfold(2, n_splits=5)
