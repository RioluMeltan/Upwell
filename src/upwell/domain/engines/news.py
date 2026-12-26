"""News-sentiment signal, with explicit publication lag."""

from __future__ import annotations

from bisect import bisect_right
from collections import defaultdict
from collections.abc import Mapping, Sequence
from typing import Any

from upwell.domain.core.artifact import ArtifactStore, Provenance
from upwell.domain.core.result import Result
from upwell.domain.core.tables import write_table_artifact
from upwell.domain.engines.vector import _STRATEGY_HASH
from upwell.domain.quant.costs import CostModel
from upwell.domain.quant.metrics import summarise


def _align_scores(
    scores: Sequence[Mapping[str, Any]],
    dates: Sequence[str],
    lag_sessions: int,
) -> dict[str, float]:
    buckets: dict[str, list[float]] = defaultdict(list)
    for row in scores:
        published = str(row.get("published_at") or "")
        if not published:
            continue
        day = published[:10]
        if lag_sessions >= 1:
            index = bisect_right(dates, day)
        else:
            index = dates.index(day) if day in dates else bisect_right(dates, day)
        if index < len(dates):
            buckets[dates[index]].append(float(row.get("score", 0.0)))
    return {day: sum(values) / len(values) for day, values in buckets.items() if values}


def news_backtest(
    bars: Sequence[dict[str, Any]],
    scores: Sequence[Mapping[str, Any]],
    *,
    store: ArtifactStore,
    lag_sessions: int = 1,
    threshold: float = 0.0,
    costs: CostModel | None = None,
    annualisation: int = 252,
    seed: int = 8123,
    data_hash: str = "",
    n_trials: int = 1,
    freq: str = "1d",
) -> Result:
    if not bars:
        raise ValueError("news backtest received no bars; pass a bars artifact")
    model = costs or CostModel()
    by_instrument: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    dates_set: set[str] = set()
    for row in bars:
        day = str(row["ts"])[:10]
        dates_set.add(day)
        by_instrument[str(row["instrument_id"])][day] = dict(row)
    dates = sorted(dates_set)
    signal = _align_scores(scores, dates, lag_sessions)
    ids = sorted(by_instrument)

    positions = {instrument: 0.0 for instrument in ids}
    equity = 1.0
    equity_rows: list[dict[str, Any]] = []
    position_rows: list[dict[str, Any]] = []
    trades: list[dict[str, Any]] = []
    returns: list[float] = []
    turnover: list[float] = []
    cost_returns: list[float] = []
    previous_close: dict[str, float] = {}

    for index, day in enumerate(dates):
        exposure = 0.0
        if index > 0:
            period_return = 0.0
            period_cost = 0.0
            period_turnover = 0.0
            target = 1.0 if signal.get(day, 0.0) > threshold else 0.0
            for instrument in ids:
                bar = by_instrument[instrument].get(day)
                prev = by_instrument[instrument].get(dates[index - 1])
                if bar is None or prev is None:
                    continue
                close = float(bar["close"])
                prior = float(prev["close"])
                delta = target - positions[instrument]
                if delta != 0:
                    side = "buy" if delta > 0 else "sell"
                    adv = float(bar.get("volume") or 0.0) or None
                    bps = model.cost_bps(side, notional=1.0, adv=adv)
                    cost = bps / 10_000.0 * abs(delta)
                    period_cost += cost / len(ids)
                    period_turnover += abs(delta) / len(ids)
                    trades.append(
                        {
                            "ts": day,
                            "instrument_id": instrument,
                            "side": side,
                            "qty": abs(delta),
                            "px_fill": close * (1.0 + (1 if delta > 0 else -1) * bps / 10_000.0),
                            "cost": cost,
                            "pnl": None,
                        }
                    )
                    positions[instrument] = target
                period_return += positions[instrument] * (close / prior - 1.0) / len(ids)
                previous_close[instrument] = close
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
            "strategy": "news_signal",
            "params": {"lag_sessions": lag_sessions, "threshold": threshold},
            "engine": "news",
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
        strategy={
            "name": "news_signal",
            "params": {"lag_sessions": lag_sessions, "threshold": threshold},
            "code_hash": _STRATEGY_HASH,
        },
        spec={
            "symbols": ids,
            "start": dates[0],
            "end": dates[-1],
            "freq": freq,
            "engine": "news",
            "lag_sessions": lag_sessions,
            "threshold": threshold,
            "seed": seed,
            "annualisation": annualisation,
            "costs": model.summary(),
        },
        equity=equity_artifact.id,
        trades=trades_artifact.id,
        positions=positions_artifact.id,
        metrics=metrics,
        data_hash=data_hash,
    )
