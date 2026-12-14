"""Models: feature contracts, the estimator registry and forecasts."""

from __future__ import annotations

from .contract import FeatureContract
from .forecast import forecast_series
from .linear import fit_ridge, predict_rows
from .registry import ESTIMATORS, ModelRecord

__all__ = [
    "ESTIMATORS",
    "FeatureContract",
    "ModelRecord",
    "fit_ridge",
    "forecast_series",
    "predict_rows",
]
