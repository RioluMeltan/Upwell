"""The fitted-model record and the estimator registry."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from upwell.domain.models.contract import FeatureContract

ESTIMATORS = {"ridge", "xgb", "lgbm", "rf", "prophet", "onnx"}


@dataclass(frozen=True, slots=True)
class ModelRecord:
    model_id: str
    estimator: str
    artifact: str
    feature_contract: FeatureContract
    target: dict[str, Any]
    train: dict[str, Any]
    params: dict[str, Any]
    seed: int
    metrics: dict[str, Any]
    provenance: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "estimator": self.estimator,
            "artifact": self.artifact,
            "feature_contract": self.feature_contract.to_dict(),
            "target": dict(self.target),
            "train": dict(self.train),
            "params": dict(self.params),
            "seed": self.seed,
            "metrics": dict(self.metrics),
            "provenance": dict(self.provenance),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ModelRecord:
        return cls(
            model_id=str(data["model_id"]),
            estimator=str(data["estimator"]),
            artifact=str(data["artifact"]),
            feature_contract=FeatureContract.from_dict(data["feature_contract"]),
            target=dict(data["target"]),
            train=dict(data["train"]),
            params=dict(data.get("params") or {}),
            seed=int(data.get("seed", 0)),
            metrics=dict(data.get("metrics") or {}),
            provenance=dict(data.get("provenance") or {}),
        )
