"""Ridge regression on numpy with a stored z-score transform and feature contract."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from upwell._optional import require
from upwell.domain.core.errors import ContractError
from upwell.domain.models.contract import FeatureContract


def _arrays(
    rows: Sequence[Mapping[str, Any]],
    features: Sequence[str],
    target: str,
) -> tuple[Any, Any]:
    numpy = require("numpy", extra="data")
    x = numpy.array([[float(row[name]) for name in features] for row in rows], dtype=float)
    y = numpy.array([float(row[target]) for row in rows], dtype=float)
    return x, y


def fit_ridge(
    rows: Sequence[Mapping[str, Any]],
    *,
    features: Sequence[str],
    target: str,
    alpha: float = 1.0,
    standardize: bool = True,
    test_fraction: float = 0.2,
) -> dict[str, Any]:
    numpy = require("numpy", extra="data")
    if not rows:
        raise ContractError("fit received no rows; pass a non-empty table artifact")
    missing = [name for name in (*features, target) if name not in rows[0]]
    if missing:
        raise ContractError(f"columns missing from data: {missing}")
    cut = max(2, int(len(rows) * (1.0 - test_fraction)))
    train, test = list(rows[:cut]), list(rows[cut:])
    if not test:
        test = train[-max(1, len(train) // 5) :]
    x_train, y_train = _arrays(train, features, target)
    x_test, y_test = _arrays(test, features, target)

    means = x_train.mean(axis=0) if standardize else numpy.zeros(len(features))
    stds = x_train.std(axis=0) if standardize else numpy.ones(len(features))
    stds = numpy.where(stds == 0, 1.0, stds)
    z_train = (x_train - means) / stds
    z_test = (x_test - means) / stds

    design = numpy.column_stack([numpy.ones(len(z_train)), z_train])
    penalty = numpy.eye(design.shape[1]) * alpha
    penalty[0, 0] = 0.0
    coefficients = numpy.linalg.solve(design.T @ design + penalty, design.T @ y_train)
    intercept, weights = float(coefficients[0]), coefficients[1:]

    predictions = intercept + z_test @ weights
    errors = predictions - y_test
    mse = float(numpy.mean(errors * errors))
    if float(numpy.std(predictions)) == 0.0 or float(numpy.std(y_test)) == 0.0:
        ic = 0.0
    else:
        ic = float(numpy.corrcoef(predictions, y_test)[0, 1])
    return {
        "intercept": intercept,
        "coef": [float(value) for value in weights],
        "means": [float(value) for value in means],
        "stds": [float(value) for value in stds],
        "transform": "zscore_train" if standardize else "none",
        "metrics": {"mse": mse, "ic": ic, "ic_ir": ic, "n_train": len(train), "n_test": len(test)},
        "train_start": str(train[0].get("ts", "")),
        "train_end": str(train[-1].get("ts", "")),
        "test_start": str(test[0].get("ts", "")),
        "test_end": str(test[-1].get("ts", "")),
    }


def predict_rows(
    rows: Sequence[Mapping[str, Any]],
    *,
    contract: FeatureContract,
    weights: Mapping[str, Any],
) -> list[dict[str, Any]]:
    numpy = require("numpy", extra="data")
    names = list(contract.names)
    x = numpy.array([[float(row[name]) for name in names] for row in rows], dtype=float)
    means = numpy.array(weights.get("means") or [0.0] * len(names), dtype=float)
    stds = numpy.array(weights.get("stds") or [1.0] * len(names), dtype=float)
    stds = numpy.where(stds == 0, 1.0, stds)
    z = (x - means) / stds if weights.get("transform", "zscore_train") == "zscore_train" else x
    predictions = float(weights["intercept"]) + z @ numpy.array(weights["coef"], dtype=float)
    out = []
    for row, value in zip(rows, predictions, strict=True):
        out.append({"ts": row.get(contract.index), "prediction": float(value)})
    return out
