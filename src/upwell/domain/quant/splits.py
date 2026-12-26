"""Purged K-fold splits: the label horizon and an embargo sit between train and test."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Fold:
    train: tuple[int, ...]
    test: tuple[int, ...]


def purged_kfold(
    n_samples: int,
    *,
    n_splits: int = 5,
    horizon: int = 1,
    embargo: int = 0,
) -> list[Fold]:
    """Contiguous test folds; training data is purged by ``horizon`` and ``embargo``.

    A training row whose label looks ``horizon`` bars into the future would
    overlap the test fold, so it is removed rather than trusted.
    """
    if n_splits < 2:
        raise ValueError("n_splits is below 2; request at least two splits")
    if n_samples < n_splits:
        raise ValueError("n_samples is smaller than n_splits; provide more samples or fewer splits")
    if horizon < 0 or embargo < 0:
        raise ValueError("horizon or embargo is negative; pass zero or a positive bar count")

    folds: list[Fold] = []
    for fold in range(n_splits):
        start = round(fold * n_samples / n_splits)
        end = round((fold + 1) * n_samples / n_splits)
        train = tuple(
            index for index in range(n_samples) if index < start - horizon or index >= end + embargo
        )
        folds.append(Fold(train=train, test=tuple(range(start, end))))
    return folds


def walk_forward_splits(
    n_samples: int,
    *,
    n_splits: int = 5,
    min_train: int = 1,
) -> Iterator[Fold]:
    """Expanding-window walk-forward: train on the past, test on the next block."""
    block = n_samples // (n_splits + 1)
    if block < 1:
        raise ValueError("not enough samples for the requested splits; add data or reduce n_splits")
    for fold in range(1, n_splits + 1):
        train_end = fold * block
        test_end = min(n_samples, train_end + block)
        if train_end < min_train or train_end >= n_samples:
            continue
        yield Fold(
            train=tuple(range(0, train_end)),
            test=tuple(range(train_end, test_end)),
        )
