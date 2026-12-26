"""Event-driven backtest: DataView per decision bar, ExecutionModel for every fill."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from typing import Any

from upwell.domain.core.artifact import Artifact, ArtifactStore, Provenance
from upwell.domain.core.hashing import hash_value
from upwell.domain.core.result import Result
from upwell.domain.core.tables import write_table_artifact
from upwell.domain.data.view import DataView
from upwell.domain.engines.base import ExecutionModel, Fill, Order
from upwell.domain.engines.vector import _STRATEGY_HASH
from upwell.domain.quant.costs import CostModel
from upwell.domain.quant.metrics import summarise

_EVENT_STRATEGIES = {"momentum", "buy_and_hold", "momentum_next_close"}


class _SliceSource:
    """Hands DataView a point-in-time prefix; only rows <= as_of are ever exposed."""

    def __init__(self, rows: Sequence[dict[str, Any]], run_id: str) -> None:
        self._rows = rows
        self.run_id = run_id
        self._slices: dict[str, list[dict[str, Any]]] = {}
        self._sequence = 0

    def bars(
        self,
        *,
        instrument_ids: Sequence[str],
        start: Any,
        end: Any,
        freq: str,
        adjustment: str,
        fields: Sequence[str] | None,
        as_of: str,
    ) -> Artifact:
        day = as_of[:10]
        wanted = set(instrument_ids)
        selected = [
            dict(row)
            for row in self._rows
            if row["instrument_id"] in wanted and str(row["ts"])[:10] <= day
        ]
        self._sequence += 1
        artifact_id = f"view_{self.run_id}_{self._sequence}"
        self._slices[artifact_id] = selected
        return Artifact(
            id=artifact_id,
            kind="table",
            path="",
            sha256=hash_value(selected),
            bytes=0,
            run_id=self.run_id,
            created_at=as_of,
            rows=len(selected),
            columns=sorted(selected[0]) if selected else [],
            as_of=as_of,
        )

    def rows(self, artifact_id: str) -> list[dict[str, Any]]:
        return self._slices[artifact_id]

    def calendar(self, *, venue: str, start: Any, end: Any) -> Artifact:
        raise NotImplementedError(
            "event engine was given another artifact type; pass a bars artifact"
        )

    def universe(self, *, spec: str, as_of: str) -> Artifact:
        raise NotImplementedError(
            "event engine was given another artifact type; pass a bars artifact"
        )


def _signal(strategy: str, closes: Sequence[float], params: Mapping[str, Any]) -> float:
    if strategy == "buy_and_hold":
        return 1.0
    lookback = int(params.get("lookback", 20))
    if len(closes) <= lookback:
        return 0.0
    return 1.0 if closes[-1] > closes[-1 - lookback] else 0.0


def event_backtest(
    bars: Sequence[dict[str, Any]],
    *,
    store: ArtifactStore,
    strategy: str = "momentum",
    params: Mapping[str, Any] | None = None,
    costs: CostModel | None = None,
    annualisation: int = 252,
    seed: int = 8123,
    data_hash: str = "",
    freq: str = "1d",
    n_trials: int = 1,
) -> Result:
    if strategy not in _EVENT_STRATEGIES:
        raise ValueError(f"unknown event strategy {strategy!r}")
    if not bars:
        raise ValueError(
            "event backtest received no bars; pass a bars artifact with at least one row"
        )
    options = dict(params or {})
    model = costs or CostModel()
    execution = ExecutionModel(
        cost_model=model,
        fill="next_open",
        participation_cap=float(options.get("participation_cap", 0.05)),
        reject_if_no_liquidity=bool(options.get("reject_if_no_liquidity", True)),
    )

    by_instrument: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    dates: set[str] = set()
    for row in bars:
        day = str(row["ts"])[:10]
        dates.add(day)
        by_instrument[str(row["instrument_id"])][day] = dict(row)
    calendar = sorted(dates)
    if len(calendar) < 2:
        raise ValueError(
            "event backtest needs at least two bars; add more history or use the vector engine"
        )
    ids = sorted(by_instrument)

    history: dict[str, list[float]] = {instrument: [] for instrument in ids}
    positions: dict[str, float] = {instrument: 0.0 for instrument in ids}
    for instrument in ids:
        first = by_instrument[instrument].get(calendar[0])
        if first is not None:
            history[instrument].append(float(first["close"]))

    equity = 1.0
    equity_rows: list[dict[str, Any]] = [
        {
            "ts": calendar[0],
            "equity": equity,
            "cash": equity,
            "gross": 0.0,
            "net": 0.0,
            "exposure": 0.0,
        }
    ]
    position_rows: list[dict[str, Any]] = [
        {
            "ts": calendar[0],
            "instrument_id": instrument,
            "qty": 0.0,
            "notional": 0.0,
            "weight": 0.0,
        }
        for instrument in ids
    ]
    trades: list[dict[str, Any]] = []
    returns: list[float] = []
    turnover: list[float] = []
    cost_returns: list[float] = []
    warnings: list[str] = []
    previous_day = calendar[0]

    for day in calendar[1:]:
        source = _SliceSource(bars, store.run_id)
        view = DataView(f"{previous_day}T23:59:59Z", source=source)

        if strategy == "momentum_next_close":
            # Deliberately leaky: asking for the decision bar's future data. The
            # DataView guard must refuse this before the strategy can act on it.
            view.bars(ids, start=calendar[0], end=day)

        targets: dict[str, float] = {}
        for instrument in ids:
            handle = view.bars([instrument], start=calendar[0], end=previous_day)
            closes = [float(row["close"]) for row in source.rows(handle.id)]
            targets[instrument] = _signal(strategy, closes, options)

        period_return = 0.0
        period_cost = 0.0
        period_turnover = 0.0
        for instrument in ids:
            bar = by_instrument[instrument].get(day)
            if bar is None:
                continue
            previous_close = history[instrument][-1] if history[instrument] else float(bar["open"])
            old_position = positions[instrument]
            target = targets[instrument]
            new_position = old_position
            delta = target - old_position
            if delta != 0:
                side = "buy" if delta > 0 else "sell"
                adv = float(bar.get("volume") or 0.0) or None
                fill = execution.fill_order(
                    Order(instrument, side, abs(delta), day),
                    bar,
                    adv=adv,
                )
                if isinstance(fill, Fill):
                    new_position = target
                    reference = execution.reference_price(bar)
                    cost = abs(fill.price - reference) / reference * abs(delta)
                    period_cost += cost / len(ids)
                    trades.append(
                        {
                            "ts": day,
                            "instrument_id": instrument,
                            "side": side,
                            "qty": abs(delta),
                            "px_fill": fill.price,
                            "cost": cost,
                            "pnl": None,
                        }
                    )
                else:
                    warnings.append(f"{day} {instrument}: {fill.reason}")
                period_turnover += abs(new_position - old_position) / len(ids)

            open_price = float(bar.get("open", bar["close"]))
            close_price = float(bar["close"])
            overnight = old_position * (open_price / previous_close - 1.0)
            intraday = new_position * (close_price / open_price - 1.0)
            period_return += (overnight + intraday) / len(ids)
            positions[instrument] = new_position
            history[instrument].append(close_price)

        returns.append(period_return - period_cost)
        turnover.append(period_turnover)
        cost_returns.append(period_cost)
        equity *= 1.0 + returns[-1]
        exposure = sum(positions.values()) / len(ids)
        equity_rows.append(
            {
                "ts": day,
                "equity": equity,
                "cash": equity * (1.0 - exposure),
                "gross": equity * exposure,
                "net": equity * exposure,
                "exposure": exposure,
            }
        )
        for instrument in ids:
            weight = positions[instrument] / len(ids)
            position_rows.append(
                {
                    "ts": day,
                    "instrument_id": instrument,
                    "qty": positions[instrument],
                    "notional": weight * equity,
                    "weight": weight,
                }
            )
        previous_day = day

    metrics = summarise(
        returns,
        annualisation,
        turnover=turnover,
        cost_returns=cost_returns,
        n_trials=n_trials,
    )
    metrics["n_trades"] = len(trades)
    metrics["avg_hold_days"] = 0.0
    provenance = Provenance(
        tool="backtest",
        args={
            "strategy": strategy,
            "params": options,
            "engine": "event",
            "annualisation": annualisation,
            "seed": seed,
        },
        data_hash=data_hash,
        code_hash=_STRATEGY_HASH,
    )
    equity_artifact = write_table_artifact(store, equity_rows, name="equity", provenance=provenance)
    trades_artifact = write_table_artifact(store, trades, name="trades", provenance=provenance)
    positions_artifact = write_table_artifact(
        store, position_rows, name="positions", provenance=provenance
    )
    return Result(
        run_id=store.run_id,
        strategy={"name": strategy, "params": options, "code_hash": _STRATEGY_HASH},
        spec={
            "symbols": ids,
            "start": calendar[0],
            "end": calendar[-1],
            "freq": freq,
            "engine": "event",
            "seed": seed,
            "annualisation": annualisation,
            "costs": model.summary(),
        },
        equity=equity_artifact.id,
        trades=trades_artifact.id,
        positions=positions_artifact.id,
        metrics=metrics,
        data_hash=data_hash,
        warnings=warnings[:20],
    )
