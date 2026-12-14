"""The one result envelope every engine returns."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

RESULT_SCHEMA = "upwell.result.v1"


@dataclass(frozen=True, slots=True)
class Result:
    run_id: str
    strategy: dict[str, Any]
    spec: dict[str, Any]
    equity: str
    trades: str
    positions: str
    metrics: dict[str, Any]
    data_hash: str
    warnings: list[str] = field(default_factory=list)
    nulls: dict[str, Any] = field(default_factory=dict)
    reproduced_from: str | None = None
    schema: str = RESULT_SCHEMA

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "run_id": self.run_id,
            "strategy": self.strategy,
            "spec": self.spec,
            "equity": self.equity,
            "trades": self.trades,
            "positions": self.positions,
            "metrics": dict(self.metrics),
            "warnings": list(self.warnings),
            "nulls": dict(self.nulls),
            "data_hash": self.data_hash,
            "reproduced_from": self.reproduced_from,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Result:
        return cls(
            run_id=str(data["run_id"]),
            strategy=dict(data["strategy"]),
            spec=dict(data["spec"]),
            equity=str(data["equity"]),
            trades=str(data["trades"]),
            positions=str(data["positions"]),
            metrics=dict(data["metrics"]),
            data_hash=str(data["data_hash"]),
            warnings=list(data.get("warnings") or []),
            nulls=dict(data.get("nulls") or {}),
            reproduced_from=data.get("reproduced_from"),
            schema=str(data.get("schema", RESULT_SCHEMA)),
        )
