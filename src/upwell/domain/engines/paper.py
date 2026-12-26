"""Paper broker: the same ExecutionModel as the backtest, behind deterministic policy gates."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Literal

from upwell.domain.core.clock import Clock, SystemClock
from upwell.domain.engines.base import ExecutionModel, Fill, Order, Rejection
from upwell.domain.quant.costs import CostModel

PaperOrderStatus = Literal["open", "filled", "rejected", "cancelled"]
PaperAction = Literal["place", "cancel", "flatten"]

GATE_PAPER_ONLY = "paper-only"
GATE_SIZE = "size"
GATE_PARTICIPATION = "participation"
GATE_POSITION = "position"
GATE_RISK = "risk"
GATE_QUOTE = "quote"

JOURNAL_SCHEMA = "upwell.paper.v1"


@dataclass(frozen=True, slots=True)
class PolicyRejection(Rejection):
    """A Rejection that names the deterministic policy gate that refused it."""

    gate: str = ""


def _reject(
    instrument_id: str,
    side: str,
    quantity: float,
    gate: str,
    detail: str,
    ts: str,
) -> PolicyRejection:
    return PolicyRejection(
        instrument_id,
        side,
        quantity,
        f"{gate}: {detail}",
        ts,
        gate=gate,
    )


def _gate_of(rejection: Rejection) -> str | None:
    if isinstance(rejection, PolicyRejection):
        return rejection.gate
    if ":" in rejection.reason:
        return rejection.reason.split(":", 1)[0].strip()
    return None


def _bar_mark(bar: Mapping[str, Any], execution: ExecutionModel) -> float:
    close = bar.get("close")
    if close is not None:
        return float(close)
    return execution.reference_price(bar)


@dataclass(slots=True)
class _OrderRecord:
    order_id: str
    instrument_id: str
    side: str
    quantity: float
    ts: str
    order_type: str = "market"
    tif: str = "day"
    limit: float | None = None
    status: PaperOrderStatus = "open"
    reason: str | None = None
    gate: str | None = None
    fill_price: float | None = None
    estimated_cost: float | None = None
    realised_cost: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "order_id": self.order_id,
            "instrument_id": self.instrument_id,
            "symbol": self.instrument_id,
            "side": self.side,
            "quantity": self.quantity,
            "ts": self.ts,
            "order_type": self.order_type,
            "tif": self.tif,
            "limit": self.limit,
            "status": self.status,
            "reason": self.reason,
            "gate": self.gate,
            "fill_price": self.fill_price,
            "estimated_cost": self.estimated_cost,
            "realised_cost": self.realised_cost,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> _OrderRecord:
        return cls(
            order_id=str(data["order_id"]),
            instrument_id=str(data["instrument_id"]),
            side=str(data["side"]),
            quantity=float(data["quantity"]),
            ts=str(data["ts"]),
            order_type=str(data.get("order_type", "market")),
            tif=str(data.get("tif", "day")),
            limit=None if data.get("limit") is None else float(data["limit"]),
            status=str(data.get("status", "open")),  # type: ignore[arg-type]
            reason=None if data.get("reason") is None else str(data["reason"]),
            gate=None if data.get("gate") is None else str(data["gate"]),
            fill_price=None if data.get("fill_price") is None else float(data["fill_price"]),
            estimated_cost=(
                None if data.get("estimated_cost") is None else float(data["estimated_cost"])
            ),
            realised_cost=(
                None if data.get("realised_cost") is None else float(data["realised_cost"])
            ),
        )


@dataclass(slots=True)
class _FillRecord:
    order_id: str
    fill: Fill
    modelled_cost: float
    realised_cost: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "order_id": self.order_id,
            "fill": asdict(self.fill),
            "modelled_cost": self.modelled_cost,
            "realised_cost": self.realised_cost,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> _FillRecord:
        raw = data["fill"]
        fill = Fill(
            instrument_id=str(raw["instrument_id"]),
            side=str(raw["side"]),
            quantity=float(raw["quantity"]),
            price=float(raw["price"]),
            cost=float(raw["cost"]),
            ts=str(raw["ts"]),
        )
        return cls(
            order_id=str(data["order_id"]),
            fill=fill,
            modelled_cost=float(data.get("modelled_cost", fill.cost)),
            realised_cost=float(data.get("realised_cost", fill.cost)),
        )


class PaperBroker:
    """A deterministic, journaled paper broker driven by ``ExecutionModel``.

    Paper is the only mode that places orders by default. The broker never talks
    to a venue: quotes/bars are injected through ``set_bar``/``set_quote`` or
    passed explicitly, so tests and research runs stay offline.
    """

    def __init__(
        self,
        root: str | Path = ".",
        *,
        execution: ExecutionModel | None = None,
        cost_model: CostModel | None = None,
        mode: str = "paper",
        initial_cash: float = 100_000.0,
        max_order_qty: float | None = None,
        max_order_notional: float | None = None,
        max_position: float | None = None,
        max_participation: float | None = None,
        max_gross_exposure: float | None = None,
        max_drawdown: float | None = None,
        allow_short: bool = True,
        bars: Mapping[str, Mapping[str, Any]] | None = None,
        clock: Clock | None = None,
    ) -> None:
        if initial_cash <= 0:
            raise ValueError("initial_cash is not positive; pass an amount above zero")
        if execution is not None and cost_model is not None:
            execution = replace(execution, cost_model=cost_model)
        self.execution = execution or ExecutionModel(cost_model or CostModel())
        self.cost_model = self.execution.cost_model
        self.mode = mode
        self.initial_cash = float(initial_cash)
        self.max_order_qty = None if max_order_qty is None else float(max_order_qty)
        self.max_order_notional = None if max_order_notional is None else float(max_order_notional)
        self.max_position = None if max_position is None else float(max_position)
        self.max_participation = (
            float(max_participation)
            if max_participation is not None
            else float(self.execution.participation_cap)
        )
        self.max_gross_exposure = None if max_gross_exposure is None else float(max_gross_exposure)
        self.max_drawdown = None if max_drawdown is None else float(max_drawdown)
        self.allow_short = allow_short
        self.clock = clock or SystemClock()

        self.root = Path(root)
        self.journal_path = self.root / "paper" / "journal.json"

        self._bars: dict[str, dict[str, Any]] = {}
        self._adv: dict[str, float | None] = {}
        self._marks: dict[str, float] = {}
        self._positions: dict[str, float] = {}
        self._avg_prices: dict[str, float] = {}
        self._cash = self.initial_cash
        self._realised_pnl = 0.0
        self._high_water_mark = self.initial_cash
        self._orders: dict[str, _OrderRecord] = {}
        self._order_sequence = 0
        self._fills: list[_FillRecord] = []
        self._rejections: list[Rejection] = []
        self._last_order_id: str | None = None

        if bars:
            for instrument_id, bar in bars.items():
                self.set_bar(instrument_id, bar)
        self._load_journal()

    # ------------------------------------------------------------------ market data

    def set_bar(
        self,
        instrument_id: str,
        bar: Mapping[str, Any],
        *,
        adv: float | None = None,
    ) -> None:
        """Inject an offline OHLCV bar for an instrument."""
        payload = dict(bar)
        self._bars[instrument_id] = payload
        if adv is not None:
            self._adv[instrument_id] = float(adv)
        elif payload.get("adv") is not None:
            self._adv[instrument_id] = float(payload["adv"])
        elif payload.get("volume") is not None:
            self._adv[instrument_id] = float(payload["volume"])
        self._marks[instrument_id] = _bar_mark(payload, self.execution)

    def set_quote(
        self,
        instrument_id: str,
        price: float,
        *,
        adv: float | None = None,
    ) -> None:
        """Inject a flat quote (open/high/low/close all equal to ``price``)."""
        if price <= 0:
            raise ValueError("quote price is not positive; pass a price above zero")
        bar: dict[str, Any] = {
            "open": float(price),
            "high": float(price),
            "low": float(price),
            "close": float(price),
        }
        if adv is not None:
            bar["volume"] = float(adv)
        self.set_bar(instrument_id, bar, adv=adv)

    def _market(
        self,
        instrument_id: str,
        bar: Mapping[str, Any] | None = None,
        adv: float | None = None,
    ) -> tuple[Mapping[str, Any] | None, float | None]:
        resolved_bar: Mapping[str, Any] | None = (
            bar if bar is not None else self._bars.get(instrument_id)
        )
        if resolved_bar is None:
            return None, None
        resolved_adv = adv
        if resolved_adv is None and bar is not None:
            if bar.get("adv") is not None:
                resolved_adv = float(bar["adv"])
            elif bar.get("volume") is not None:
                resolved_adv = float(bar["volume"])
        if resolved_adv is None:
            resolved_adv = self._adv.get(instrument_id)
        return resolved_bar, resolved_adv

    # ------------------------------------------------------------------ account state

    @property
    def last_order_id(self) -> str | None:
        return self._last_order_id

    def positions(self) -> dict[str, float]:
        return {
            instrument_id: quantity
            for instrument_id, quantity in self._positions.items()
            if abs(quantity) > 1e-12
        }

    def fills(self) -> list[Fill]:
        return [record.fill for record in self._fills]

    def order_records(self) -> list[dict[str, Any]]:
        return [record.to_dict() for record in self._orders.values()]

    def fill_records(self) -> list[dict[str, Any]]:
        return [record.to_dict() for record in self._fills]

    def open_orders(self) -> list[dict[str, Any]]:
        return [record.to_dict() for record in self._orders.values() if record.status == "open"]

    def cost_summary(self) -> dict[str, Any]:
        modelled = sum(record.modelled_cost for record in self._fills)
        realised = sum(record.realised_cost for record in self._fills)
        return {
            "n_fills": len(self._fills),
            "modelled_cost": modelled,
            "realised_cost": realised,
            "ratio": self.modelled_vs_realised(),
        }

    def modelled_vs_realised(self) -> float:
        """Total estimated cost divided by total realised fill cost."""
        modelled = sum(record.modelled_cost for record in self._fills)
        realised = sum(record.realised_cost for record in self._fills)
        if realised > 1e-12:
            return modelled / realised
        return 1.0 if modelled <= 1e-12 else 0.0

    def _mark_price(self, instrument_id: str, bar: Mapping[str, Any] | None = None) -> float:
        if bar is not None:
            return _bar_mark(bar, self.execution)
        if instrument_id in self._marks:
            return self._marks[instrument_id]
        if instrument_id in self._avg_prices:
            return self._avg_prices[instrument_id]
        return 0.0

    def _equity(self, positions: Mapping[str, float] | None = None) -> float:
        held = self._positions if positions is None else positions
        market_value = sum(
            quantity * self._mark_price(instrument_id)
            for instrument_id, quantity in held.items()
            if abs(quantity) > 1e-12
        )
        return self._cash + market_value

    def _drawdown(self, equity: float | None = None) -> float:
        if self._high_water_mark <= 0:
            return 0.0
        value = self._equity() if equity is None else equity
        return max(0.0, 1.0 - value / self._high_water_mark)

    def pnl(self) -> dict[str, Any]:
        equity = self._equity()
        total = equity - self.initial_cash
        return {
            "initial_cash": self.initial_cash,
            "cash": self._cash,
            "equity": equity,
            "realised_pnl": self._realised_pnl,
            "unrealised_pnl": total - self._realised_pnl,
            "total_pnl": total,
            "return_pct": total / self.initial_cash if self.initial_cash else 0.0,
            "high_water_mark": self._high_water_mark,
            "drawdown": self._drawdown(equity),
        }

    def account(self, what: str = "all") -> dict[str, Any]:
        result: dict[str, Any] = {
            "mode": self.mode,
            "positions": self.positions(),
            "pnl": self.pnl(),
            "orders": self.order_records(),
            "fills": self.fill_records(),
            "open_orders": self.open_orders(),
            "costs": self.cost_summary(),
            "modelled_vs_realised": self.modelled_vs_realised(),
        }
        if what == "all":
            return result
        if what not in result:
            raise ValueError(f"unknown account view {what!r}; use positions|pnl|orders|fills|all")
        return {"what": what, what: result[what]}

    # ------------------------------------------------------------------ policy gates

    def _check_gates(
        self,
        instrument_id: str,
        side: str,
        quantity: float,
        ts: str,
        bar: Mapping[str, Any],
        adv: float | None,
        *,
        reduce_only: bool = False,
    ) -> Rejection | None:
        if self.mode != "paper":
            return _reject(
                instrument_id,
                side,
                quantity,
                GATE_PAPER_ONLY,
                f"mode {self.mode!r} is not paper",
                ts,
            )
        if side not in {"buy", "sell"} or quantity <= 0:
            return Rejection(instrument_id, side, quantity, "invalid order", ts)

        if reduce_only:
            return None

        reference = self.execution.reference_price(bar)
        notional = quantity * reference

        if self.max_order_qty is not None and quantity > self.max_order_qty:
            return _reject(
                instrument_id,
                side,
                quantity,
                GATE_SIZE,
                f"quantity {quantity:g} exceeds max_order_qty {self.max_order_qty:g}",
                ts,
            )
        if self.max_order_notional is not None and notional > self.max_order_notional:
            return _reject(
                instrument_id,
                side,
                quantity,
                GATE_SIZE,
                f"notional {notional:g} exceeds max_order_notional {self.max_order_notional:g}",
                ts,
            )
        if (
            self.max_participation is not None
            and self.max_participation > 0
            and adv is not None
            and adv > 0
            and quantity > adv * self.max_participation
        ):
            return _reject(
                instrument_id,
                side,
                quantity,
                GATE_PARTICIPATION,
                f"quantity {quantity:g} exceeds {self.max_participation:g} of adv {adv:g}",
                ts,
            )

        current = self._positions.get(instrument_id, 0.0)
        signed = quantity if side == "buy" else -quantity
        projected = current + signed
        if self.max_position is not None and abs(projected) > self.max_position:
            return _reject(
                instrument_id,
                side,
                quantity,
                GATE_POSITION,
                f"projected position {projected:g} exceeds max_position {self.max_position:g}",
                ts,
            )
        if not self.allow_short and projected < -1e-12:
            return _reject(
                instrument_id,
                side,
                quantity,
                GATE_POSITION,
                f"short positions are not allowed (projected {projected:g})",
                ts,
            )

        risk = self._check_risk(instrument_id, current, projected, bar, ts)
        if risk is not None:
            return risk
        return None

    def _check_risk(
        self,
        instrument_id: str,
        current: float,
        projected: float,
        bar: Mapping[str, Any],
        ts: str,
    ) -> Rejection | None:
        if self.max_gross_exposure is None and self.max_drawdown is None:
            return None
        marks = dict(self._marks)
        marks[instrument_id] = _bar_mark(bar, self.execution)
        current_positions = {
            key: value for key, value in self._positions.items() if abs(value) > 1e-12
        }
        projected_positions = dict(current_positions)
        if abs(projected) <= 1e-12:
            projected_positions.pop(instrument_id, None)
        else:
            projected_positions[instrument_id] = projected
        current_gross = sum(
            abs(quantity) * marks.get(key, self._avg_prices.get(key, 0.0))
            for key, quantity in current_positions.items()
        )
        projected_gross = sum(
            abs(quantity) * marks.get(key, self._avg_prices.get(key, 0.0))
            for key, quantity in projected_positions.items()
        )
        equity = self._cash + sum(
            quantity * marks.get(key, self._avg_prices.get(key, 0.0))
            for key, quantity in current_positions.items()
        )
        if self.max_gross_exposure is not None:
            ratio = projected_gross / equity if equity > 0 else float("inf")
            if ratio > self.max_gross_exposure:
                return _reject(
                    instrument_id,
                    "buy" if projected > current else "sell",
                    abs(projected - current),
                    GATE_RISK,
                    f"gross exposure {ratio:.4g} exceeds {self.max_gross_exposure:g}",
                    ts,
                )
        if self.max_drawdown is not None and projected_gross > current_gross + 1e-12:
            drawdown = self._drawdown(equity)
            if drawdown >= self.max_drawdown:
                return _reject(
                    instrument_id,
                    "buy" if projected > current else "sell",
                    abs(projected - current),
                    GATE_RISK,
                    f"drawdown {drawdown:.4g} exceeds {self.max_drawdown:g}",
                    ts,
                )
        return None

    # ------------------------------------------------------------------ execution

    def _new_order(
        self,
        instrument_id: str,
        side: str,
        quantity: float,
        ts: str,
        *,
        order_type: str = "market",
        tif: str = "day",
        limit: float | None = None,
    ) -> _OrderRecord:
        self._order_sequence += 1
        order_id = f"ord_{self._order_sequence:06d}"
        record = _OrderRecord(
            order_id=order_id,
            instrument_id=instrument_id,
            side=side,
            quantity=quantity,
            ts=ts,
            order_type=order_type,
            tif=tif,
            limit=limit,
        )
        self._orders[order_id] = record
        self._last_order_id = order_id
        return record

    def _estimate_cost(
        self,
        order: Order,
        bar: Mapping[str, Any],
        adv: float | None,
    ) -> float:
        reference = self.execution.reference_price(bar)
        notional = order.quantity * reference
        bps = self.execution.cost_model.cost_bps(order.side, notional=notional, adv=adv)
        return abs(bps) / 10_000.0 * notional

    def _map_execution_rejection(self, rejection: Rejection) -> Rejection:
        if rejection.reason == "participation cap":
            return _reject(
                rejection.instrument_id,
                rejection.side,
                rejection.quantity,
                GATE_PARTICIPATION,
                rejection.reason,
                rejection.ts,
            )
        return rejection

    def _record_rejection(self, record: _OrderRecord, rejection: Rejection) -> None:
        record.status = "rejected"
        record.reason = rejection.reason
        record.gate = _gate_of(rejection)
        self._rejections.append(rejection)
        self._persist()

    def _execute_market(
        self,
        order: Order,
        *,
        order_type: str = "market",
        tif: str = "day",
        limit: float | None = None,
        bar: Mapping[str, Any] | None = None,
        adv: float | None = None,
        reduce_only: bool = False,
    ) -> tuple[_OrderRecord, Fill | Rejection]:
        record = self._new_order(
            order.instrument_id,
            order.side,
            order.quantity,
            order.ts,
            order_type=order_type,
            tif=tif,
            limit=limit,
        )
        resolved_bar, resolved_adv = self._market(order.instrument_id, bar, adv)
        if resolved_bar is None:
            rejection = _reject(
                order.instrument_id,
                order.side,
                order.quantity,
                GATE_QUOTE,
                f"no quote or bar for {order.instrument_id}",
                order.ts,
            )
            self._record_rejection(record, rejection)
            return record, rejection
        gate = self._check_gates(
            order.instrument_id,
            order.side,
            order.quantity,
            order.ts,
            resolved_bar,
            resolved_adv,
            reduce_only=reduce_only,
        )
        if gate is not None:
            self._record_rejection(record, gate)
            return record, gate
        result = self.execution.fill_order(order, resolved_bar, resolved_adv)
        if isinstance(result, Rejection):
            mapped = self._map_execution_rejection(result)
            self._record_rejection(record, mapped)
            return record, mapped
        modelled = self._estimate_cost(order, resolved_bar, resolved_adv)
        self._marks[order.instrument_id] = _bar_mark(resolved_bar, self.execution)
        self._apply_fill(record, result, modelled)
        return record, result

    def submit(
        self,
        order: Order,
        *,
        bar: Mapping[str, Any] | None = None,
        adv: float | None = None,
    ) -> Fill | Rejection:
        """Broker port: market order through the shared ExecutionModel."""
        _, result = self._execute_market(order, bar=bar, adv=adv)
        return result

    def place(
        self,
        order: Order,
        *,
        order_type: str = "market",
        tif: str = "day",
        limit: float | None = None,
        bar: Mapping[str, Any] | None = None,
        adv: float | None = None,
    ) -> dict[str, Any]:
        """Place a market or limit order and return a JSON-safe outcome."""
        if order_type not in {"market", "limit"}:
            raise ValueError("order type is unknown; choose 'market' or 'limit'")
        if order_type == "limit":
            return self._place_limit(
                order,
                tif=tif,
                limit=limit,
                bar=bar,
                adv=adv,
            )
        record, result = self._execute_market(
            order,
            order_type="market",
            tif=tif,
            bar=bar,
            adv=adv,
        )
        return self._placement_outcome(record, result)

    def _place_limit(
        self,
        order: Order,
        *,
        tif: str,
        limit: float | None,
        bar: Mapping[str, Any] | None,
        adv: float | None,
    ) -> dict[str, Any]:
        if limit is None:
            raise ValueError(
                "limit order is missing a limit price; set 'limit' or use a market order"
            )
        limit_price = float(limit)
        record = self._new_order(
            order.instrument_id,
            order.side,
            order.quantity,
            order.ts,
            order_type="limit",
            tif=tif,
            limit=limit_price,
        )
        resolved_bar, resolved_adv = self._market(order.instrument_id, bar, adv)
        if resolved_bar is None:
            rejection = _reject(
                order.instrument_id,
                order.side,
                order.quantity,
                GATE_QUOTE,
                f"no quote or bar for {order.instrument_id}",
                order.ts,
            )
            self._record_rejection(record, rejection)
            return self._placement_outcome(record, rejection)
        gate = self._check_gates(
            order.instrument_id,
            order.side,
            order.quantity,
            order.ts,
            resolved_bar,
            resolved_adv,
        )
        if gate is not None:
            self._record_rejection(record, gate)
            return self._placement_outcome(record, gate)
        modelled = self._estimate_cost(order, resolved_bar, resolved_adv)
        record.estimated_cost = modelled
        self._marks[order.instrument_id] = _bar_mark(resolved_bar, self.execution)
        candidate = self.execution.fill_order(order, resolved_bar, resolved_adv)
        if isinstance(candidate, Rejection):
            mapped = self._map_execution_rejection(candidate)
            self._record_rejection(record, mapped)
            return self._placement_outcome(record, mapped)
        if _respects_limit(order.side, candidate.price, limit_price):
            self._apply_fill(record, candidate, modelled)
            return self._placement_outcome(record, candidate)
        self._persist()
        return self._placement_outcome(record, None)

    def process_open_orders(
        self,
        instrument_id: str | None = None,
        *,
        bar: Mapping[str, Any] | None = None,
        adv: float | None = None,
    ) -> list[dict[str, Any]]:
        """Try resting limit orders against the latest injected quotes."""
        outcomes: list[dict[str, Any]] = []
        for record in list(self._orders.values()):
            if record.status != "open":
                continue
            if instrument_id is not None and record.instrument_id != instrument_id:
                continue
            resolved_bar, resolved_adv = self._market(record.instrument_id, bar, adv)
            if resolved_bar is None or record.limit is None:
                continue
            order = Order(
                record.instrument_id,
                record.side,
                record.quantity,
                self.clock.iso(),
            )
            candidate = self.execution.fill_order(order, resolved_bar, resolved_adv)
            if isinstance(candidate, Rejection):
                continue
            if not _respects_limit(record.side, candidate.price, record.limit):
                continue
            modelled = record.estimated_cost
            if modelled is None:
                modelled = self._estimate_cost(order, resolved_bar, resolved_adv)
            self._marks[record.instrument_id] = _bar_mark(resolved_bar, self.execution)
            self._apply_fill(record, candidate, modelled)
            outcomes.append(self._placement_outcome(record, candidate))
        return outcomes

    def cancel(self, order_id: str) -> bool:
        """Cancel an open order; terminal or unknown ids return False."""
        record = self._orders.get(order_id)
        if record is None or record.status != "open":
            return False
        record.status = "cancelled"
        record.reason = "cancelled"
        self._persist()
        return True

    def flatten(
        self,
        instrument_id: str | None = None,
        *,
        ts: str | None = None,
        bar: Mapping[str, Any] | None = None,
        adv: float | None = None,
    ) -> dict[str, Any]:
        """Close one or all open positions with market orders."""
        if instrument_id is not None:
            targets = [instrument_id]
        else:
            targets = [key for key, value in self._positions.items() if abs(value) > 1e-12]
        order_ts = ts or self.clock.iso()
        outcomes: list[dict[str, Any]] = []
        closed = 0.0
        for target in targets:
            position = self._positions.get(target, 0.0)
            if abs(position) <= 1e-12:
                continue
            side = "sell" if position > 0 else "buy"
            order = Order(target, side, abs(position), order_ts)
            order_bar = bar if instrument_id is not None else None
            record, result = self._execute_market(
                order,
                bar=order_bar,
                adv=adv,
                reduce_only=True,
            )
            outcome = self._placement_outcome(record, result)
            outcomes.append(outcome)
            if isinstance(result, Fill):
                closed += result.quantity
        return {
            "action": "flatten",
            "symbol": instrument_id,
            "closed": closed,
            "orders": outcomes,
            "order_ids": [outcome["order_id"] for outcome in outcomes],
            "fills": [outcome["fill"] for outcome in outcomes if outcome.get("fill")],
            "position": (
                self._positions.get(instrument_id, 0.0) if instrument_id is not None else 0.0
            ),
            "positions": self.positions(),
        }

    def order(
        self,
        action: PaperAction | str,
        symbol: str | None = None,
        qty: float | None = None,
        *,
        side: str | None = None,
        type: str = "market",
        tif: str = "day",
        limit: float | None = None,
        order_id: str | None = None,
        ts: str | None = None,
        bar: Mapping[str, Any] | None = None,
        adv: float | None = None,
    ) -> dict[str, Any]:
        """Tool-facing action verb: place, cancel or flatten."""
        if action == "place":
            if symbol is None or qty is None:
                raise ValueError("place order is missing symbol or qty; pass both")
            quantity = float(qty)
            resolved_side = side
            if resolved_side is None:
                resolved_side = "sell" if quantity < 0 else "buy"
                quantity = abs(quantity)
            elif quantity < 0:
                quantity = abs(quantity)
            order = Order(symbol, resolved_side, quantity, ts or self.clock.iso())
            outcome = self.place(
                order,
                order_type=type,
                tif=tif,
                limit=limit,
                bar=bar,
                adv=adv,
            )
            return {"action": "place", **outcome}
        if action == "cancel":
            if order_id is not None:
                cancelled = self.cancel(order_id)
                record = self._orders.get(order_id)
                return {
                    "action": "cancel",
                    "order_id": order_id,
                    "cancelled": cancelled,
                    "status": None if record is None else record.status,
                }
            if symbol is None:
                raise ValueError(
                    "cancel needs an order_id or symbol; pass one to identify the order"
                )
            ids = [
                record.order_id
                for record in self._orders.values()
                if record.status == "open" and record.instrument_id == symbol
            ]
            cancelled_ids = [identifier for identifier in ids if self.cancel(identifier)]
            return {
                "action": "cancel",
                "symbol": symbol,
                "cancelled": bool(cancelled_ids),
                "order_ids": cancelled_ids,
            }
        if action == "flatten":
            return self.flatten(symbol, ts=ts, bar=bar, adv=adv)
        raise ValueError(f"unknown order action {action!r}; use place|cancel|flatten")

    # ------------------------------------------------------------------ accounting

    def _fill_payload(
        self,
        order_id: str,
        fill: Fill,
        modelled_cost: float,
        realised_cost: float,
    ) -> dict[str, Any]:
        return {
            "order_id": order_id,
            "instrument_id": fill.instrument_id,
            "symbol": fill.instrument_id,
            "side": fill.side,
            "quantity": fill.quantity,
            "price": fill.price,
            "cost": fill.cost,
            "ts": fill.ts,
            "modelled_cost": modelled_cost,
            "realised_cost": realised_cost,
        }

    def _placement_outcome(
        self,
        record: _OrderRecord,
        result: Fill | Rejection | None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "order_id": record.order_id,
            "status": record.status,
            "symbol": record.instrument_id,
            "instrument_id": record.instrument_id,
            "side": record.side,
            "quantity": record.quantity,
            "order_type": record.order_type,
            "tif": record.tif,
            "limit": record.limit,
            "ts": record.ts,
            "gate": record.gate,
            "reason": record.reason,
            "fill": None,
            "rejection": None,
        }
        if isinstance(result, Fill):
            payload["fill"] = self._fill_payload(
                record.order_id,
                result,
                record.estimated_cost if record.estimated_cost is not None else result.cost,
                record.realised_cost if record.realised_cost is not None else result.cost,
            )
        elif isinstance(result, Rejection):
            payload["rejection"] = {
                "instrument_id": result.instrument_id,
                "side": result.side,
                "quantity": result.quantity,
                "reason": result.reason,
                "gate": _gate_of(result),
                "ts": result.ts,
            }
        return payload

    def _apply_fill(self, record: _OrderRecord, fill: Fill, modelled_cost: float) -> None:
        realised = fill.cost
        record.status = "filled"
        record.fill_price = fill.price
        record.estimated_cost = modelled_cost
        record.realised_cost = realised
        record.reason = None
        record.gate = None
        self._fills.append(
            _FillRecord(
                order_id=record.order_id,
                fill=fill,
                modelled_cost=modelled_cost,
                realised_cost=realised,
            )
        )
        self._apply_account(fill)
        self._persist()

    def _apply_account(self, fill: Fill) -> None:
        instrument_id = fill.instrument_id
        signed = fill.quantity if fill.side == "buy" else -fill.quantity
        if fill.side == "buy":
            self._cash -= fill.quantity * fill.price
        else:
            self._cash += fill.quantity * fill.price
        old_position = self._positions.get(instrument_id, 0.0)
        old_average = self._avg_prices.get(instrument_id, fill.price)
        new_position = old_position + signed
        new_average = old_average
        if abs(old_position) <= 1e-12:
            new_average = fill.price
        elif old_position * signed > 0:
            new_average = (abs(old_position) * old_average + fill.quantity * fill.price) / abs(
                new_position
            )
        elif abs(signed) <= abs(old_position) + 1e-12:
            closed = min(abs(signed), abs(old_position))
            direction = 1.0 if old_position > 0 else -1.0
            self._realised_pnl += (fill.price - old_average) * closed * direction
            if abs(new_position) <= 1e-12:
                new_average = 0.0
            elif old_position * new_position < 0:
                new_average = fill.price
        else:
            closed = abs(old_position)
            direction = 1.0 if old_position > 0 else -1.0
            self._realised_pnl += (fill.price - old_average) * closed * direction
            new_average = fill.price
        if abs(new_position) <= 1e-12:
            self._positions.pop(instrument_id, None)
            self._avg_prices.pop(instrument_id, None)
        else:
            self._positions[instrument_id] = new_position
            self._avg_prices[instrument_id] = new_average
        equity = self._equity()
        if equity > self._high_water_mark:
            self._high_water_mark = equity

    # ------------------------------------------------------------------ journal

    def _journal_payload(self) -> dict[str, Any]:
        return {
            "schema": JOURNAL_SCHEMA,
            "mode": self.mode,
            "initial_cash": self.initial_cash,
            "cash": self._cash,
            "positions": self._positions,
            "avg_prices": self._avg_prices,
            "realised_pnl": self._realised_pnl,
            "high_water_mark": self._high_water_mark,
            "next_order_sequence": self._order_sequence,
            "marks": self._marks,
            "orders": [record.to_dict() for record in self._orders.values()],
            "fills": [record.to_dict() for record in self._fills],
            "updated_at": self.clock.iso(),
        }

    def _persist(self) -> None:
        self.journal_path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(self._journal_payload(), indent=2, sort_keys=True)
        temporary = self.journal_path.with_suffix(".json.tmp")
        temporary.write_text(payload, encoding="utf-8")
        temporary.replace(self.journal_path)

    def _load_journal(self) -> None:
        if not self.journal_path.exists():
            return
        raw = json.loads(self.journal_path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict) or raw.get("schema") != JOURNAL_SCHEMA:
            raise ValueError(f"unrecognised paper journal at {self.journal_path}")
        if raw.get("mode") is not None:
            self.mode = str(raw["mode"])
        if raw.get("initial_cash") is not None:
            self.initial_cash = float(raw["initial_cash"])
        self._cash = float(raw.get("cash", self.initial_cash))
        self._positions = {
            str(key): float(value) for key, value in dict(raw.get("positions", {})).items()
        }
        self._avg_prices = {
            str(key): float(value) for key, value in dict(raw.get("avg_prices", {})).items()
        }
        self._marks = {str(key): float(value) for key, value in dict(raw.get("marks", {})).items()}
        self._realised_pnl = float(raw.get("realised_pnl", 0.0))
        self._high_water_mark = float(raw.get("high_water_mark", self.initial_cash))
        self._order_sequence = int(raw.get("next_order_sequence", 0))
        self._orders = {}
        for item in raw.get("orders", []):
            record = _OrderRecord.from_dict(item)
            self._orders[record.order_id] = record
        self._fills = [_FillRecord.from_dict(item) for item in raw.get("fills", [])]
        if self._orders:
            self._last_order_id = next(reversed(self._orders))


def _respects_limit(side: str, price: float, limit: float) -> bool:
    if side == "buy":
        return price <= limit + 1e-12
    return price >= limit - 1e-12
