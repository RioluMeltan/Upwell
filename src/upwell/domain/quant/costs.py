"""Costs are a model, not a number: each component has its own scaling."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, fields
from typing import Any, Literal

SlipageModel = Literal["none", "fixed_bps", "linear", "sqrt_impact"]

_SLIPPAGE = {"none", "fixed_bps", "linear", "sqrt_impact"}


@dataclass(frozen=True, slots=True)
class CostModel:
    commission_bps: float = 0.0
    spread_bps: float = 0.0
    slippage: SlipageModel = "none"
    impact_coef: float = 0.0
    borrow_bps_pa: float = 0.0
    financing_bps_pa: float = 0.0
    min_ticket: float = 0.0

    def __post_init__(self) -> None:
        if self.slippage not in _SLIPPAGE:
            raise ValueError(f"unknown slippage model: {self.slippage!r}")
        for name in (
            "commission_bps",
            "spread_bps",
            "impact_coef",
            "borrow_bps_pa",
            "financing_bps_pa",
            "min_ticket",
        ):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} cannot be negative")

    def cost_bps(
        self,
        side: str,
        *,
        notional: float,
        adv: float | None = None,
    ) -> float:
        if side not in {"buy", "sell"}:
            raise ValueError("trade side is unknown; choose 'buy' or 'sell'")
        total = self.commission_bps + self.spread_bps / 2.0
        participation = notional / adv if adv and adv > 0 else 0.0
        if self.slippage == "fixed_bps":
            total += self.impact_coef
        elif self.slippage == "linear":
            total += self.impact_coef * participation * 10_000.0
        elif self.slippage == "sqrt_impact" and participation > 0:
            total += self.impact_coef * math.sqrt(participation) * 10_000.0
        return total

    def fill_price(
        self,
        side: str,
        ref_price: float,
        *,
        notional: float = 0.0,
        adv: float | None = None,
    ) -> float:
        bps = self.cost_bps(side, notional=notional, adv=adv)
        direction = 1.0 if side == "buy" else -1.0
        return ref_price * (1.0 + direction * bps / 10_000.0)

    def accrual(self, notional: float, days: float) -> float:
        rate_bps = self.borrow_bps_pa + self.financing_bps_pa
        return notional * rate_bps / 10_000.0 * days / 365.0

    def summary(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CostModel:
        known = {field.name for field in fields(cls)}
        return cls(**{key: value for key, value in data.items() if key in known})
