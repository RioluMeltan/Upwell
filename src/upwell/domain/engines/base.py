"""One fill model for backtest, paper and live; the Broker port is a stub."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol

from upwell.domain.quant.costs import CostModel

FillStyle = Literal["next_open", "close", "vwap", "mid"]


@dataclass(frozen=True, slots=True)
class Order:
    instrument_id: str
    side: str
    quantity: float
    ts: str


@dataclass(frozen=True, slots=True)
class Fill:
    instrument_id: str
    side: str
    quantity: float
    price: float
    cost: float
    ts: str


@dataclass(frozen=True, slots=True)
class Rejection:
    instrument_id: str
    side: str
    quantity: float
    reason: str
    ts: str


class Broker(Protocol):
    def submit(self, order: Order) -> Fill | Rejection: ...

    def cancel(self, order_id: str) -> bool: ...

    def positions(self) -> dict[str, float]: ...

    def fills(self) -> list[Fill]: ...


@dataclass(frozen=True, slots=True)
class ExecutionModel:
    cost_model: CostModel = field(default_factory=CostModel)
    fill: FillStyle = "next_open"
    participation_cap: float = 0.05
    latency_bars: int = 0
    reject_if_no_liquidity: bool = True

    def reference_price(self, bar: Mapping[str, Any]) -> float:
        close = float(bar["close"])
        if self.fill == "next_open":
            return float(bar.get("open", close))
        if self.fill == "close":
            return close
        if self.fill == "vwap":
            if "vwap" in bar:
                return float(bar["vwap"])
            high = float(bar.get("high", close))
            low = float(bar.get("low", close))
            return (high + low + close) / 3.0
        high = float(bar.get("high", close))
        low = float(bar.get("low", close))
        return (high + low) / 2.0

    def fill_order(
        self,
        order: Order,
        bar: Mapping[str, Any],
        adv: float | None = None,
    ) -> Fill | Rejection:
        if order.side not in {"buy", "sell"} or order.quantity <= 0:
            return Rejection(
                order.instrument_id, order.side, order.quantity, "invalid order", order.ts
            )
        if self.reject_if_no_liquidity and adv is not None and adv <= 0:
            return Rejection(
                order.instrument_id, order.side, order.quantity, "no liquidity", order.ts
            )
        if (
            adv is not None
            and self.participation_cap > 0
            and order.quantity > adv * self.participation_cap
        ):
            return Rejection(
                order.instrument_id,
                order.side,
                order.quantity,
                "participation cap",
                order.ts,
            )
        reference = self.reference_price(bar)
        price = self.cost_model.fill_price(
            order.side,
            reference,
            notional=order.quantity * reference,
            adv=adv,
        )
        return Fill(
            instrument_id=order.instrument_id,
            side=order.side,
            quantity=order.quantity,
            price=price,
            cost=abs(price - reference) * order.quantity,
            ts=order.ts,
        )
