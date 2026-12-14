"""Feature contracts: column order is load-bearing, never silently reordered."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from upwell.domain.core.errors import ContractError


@dataclass(frozen=True, slots=True)
class FeatureContract:
    names: tuple[str, ...]
    dtypes: dict[str, str] = field(default_factory=dict)
    index: str = "ts"
    transform: str = "zscore_train"

    def validate(self, columns: Sequence[str]) -> None:
        present = [column for column in columns if column in self.names]
        if present != list(self.names):
            raise ContractError(
                "feature contract mismatch: "
                f"expected {list(self.names)}, got {present}; reordering is a hard error"
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "names": list(self.names),
            "dtypes": dict(self.dtypes),
            "index": self.index,
            "transform": self.transform,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> FeatureContract:
        return cls(
            names=tuple(str(name) for name in data["names"]),
            dtypes={str(key): str(value) for key, value in (data.get("dtypes") or {}).items()},
            index=str(data.get("index", "ts")),
            transform=str(data.get("transform", "zscore_train")),
        )
