"""The vector engine: fast, deterministic, and honest about what it ignores.

Phase 1 runs one instrument or an equal-weight basket, one bar of decision lag
(signal from bar ``t-1`` earns the return into bar ``t``), and pays the cost
model on every position change. No clock, no randomness, no data reads.
"""

from __future__ import annotations

import random
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from upwell.domain.core.artifact import ArtifactStore, Provenance
from upwell.domain.core.hashing import hash_value
from upwell.domain.core.result import Result
from upwell.domain.core.tables import write_table_artifact
from upwell.domain.quant.costs import CostModel
from upwell.domain.quant.kernels import build_hash, which
from upwell.domain.quant.metrics import summarise

_STRATEGIES = {
    "momentum",
    "buy_and_hold",
    "lagged_signal",
    "shuffled_entry",
}
_STRATEGY_HASH = hash_value({"library": "upwell.engines.vector", "version": 1})


def _ts(row: Mapping[str, Any]) -> str:
    value = row["ts"]
    return str(value.isoformat()) if hasattr(value, "isoformat") else str(value)


def _signal(
    strategy: str,
    closes: Sequence[float],
    params: Mapping[str, Any],
    seed: int = 8123,
) -> list[float]:
    count = len(closes)
    if strategy == "buy_and_hold":
        return [1.0] * count
    lookback = int(params.get("lookback", 20))
    if lookback < 1:
        raise ValueError("momentum lookback is below 1; pass a lookback of at least 1")
    raw = [0.0] * count
    for index in range(lookback, count):
        raw[index] = 1.0 if closes[index] > closes[index - lookback] else 0.0
    # A signal observed at the close of bar i-1 is the position held into bar i.
    positions = [0.0] + raw[:-1]
    if strategy == "lagged_signal":
        return [0.0] + positions[:-1]
    if strategy == "shuffled_entry":
        shuffled = positions[:]
        random.Random(seed).shuffle(shuffled)
        return shuffled
    return positions


def _instrument(
    rows: Sequence[Mapping[str, Any]],
    strategy: str,
    params: Mapping[str, Any],
    costs: CostModel,
    seed: int = 8123,
) -> dict[str, Any]:
    ordered = sorted(rows, key=_ts)
    timestamps = [_ts(row) for row in ordered]
    closes = [float(row["close"]) for row in ordered]
    positions = _signal(strategy, closes, params, seed)
    count = len(ordered)
    warnings: list[str] = []
    if strategy == "momentum" and count <= int(params.get("lookback", 20)):
        warnings.append(
            f"insufficient history: {count} bars for lookback "
            f"{int(params.get('lookback', 20))}; position stays flat"
        )

    returns = [0.0] * count
    for index in range(1, count):
        returns[index] = closes[index] / closes[index - 1] - 1.0

    cost_returns = [0.0] * count
    trades: list[dict[str, Any]] = []
    entry: float | None = None
    for index in range(1, count):
        change = positions[index] - positions[index - 1]
        if change == 0:
            continue
        side = "buy" if change > 0 else "sell"
        adv = float(ordered[index].get("volume") or 0.0) or None
        bps = costs.cost_bps(side, notional=1.0, adv=adv)
        cost = bps / 10_000.0 * abs(change)
        cost_returns[index] += cost
        direction = 1.0 if side == "buy" else -1.0
        pnl: float | None = None
        if side == "buy":
            entry = closes[index]
        elif entry is not None:
            pnl = closes[index] - entry - cost
            entry = None
        trades.append(
            {
                "ts": timestamps[index],
                "instrument_id": ordered[index]["instrument_id"],
                "side": side,
                "qty": abs(change),
                "px_fill": closes[index] * (1.0 + direction * bps / 10_000.0),
                "cost": cost,
                "pnl": pnl,
            }
        )

    # A backtest ends flat: the last position is liquidated at the final close.
    if positions and positions[-1] > 0:
        adv = float(ordered[-1].get("volume") or 0.0) or None
        bps = costs.cost_bps("sell", notional=1.0, adv=adv)
        cost = bps / 10_000.0 * positions[-1]
        cost_returns[-1] += cost
        trades.append(
            {
                "ts": timestamps[-1],
                "instrument_id": ordered[-1]["instrument_id"],
                "side": "sell",
                "qty": positions[-1],
                "px_fill": closes[-1] * (1.0 - bps / 10_000.0),
                "cost": cost,
                "pnl": (closes[-1] - entry - cost) if entry is not None else None,
            }
        )

    net = [positions[index] * returns[index] - cost_returns[index] for index in range(count)]
    gross = [positions[index] * returns[index] for index in range(count)]
    changes = [abs(positions[index] - positions[index - 1]) for index in range(1, count)]
    return {
        "instrument_id": ordered[0]["instrument_id"],
        "ts": timestamps,
        "positions": positions,
        "net": net,
        "gross": gross,
        "cost": cost_returns,
        "changes": changes,
        "trades": trades,
        "warnings": warnings,
    }


@dataclass(frozen=True, slots=True)
class PortfolioRun:
    per_instrument: list[dict[str, Any]]
    common: list[str]
    maps: list[dict[str, Any]]
    returns: list[float]
    turnover: list[float]
    costs: list[float]
    warnings: list[str]


def prepare_portfolio(
    bars: Sequence[dict[str, Any]],
    *,
    strategy: str,
    params: Mapping[str, Any],
    costs: CostModel,
    seed: int = 8123,
) -> PortfolioRun:
    """Everything a sweep needs: portfolio returns, costs and turnover, no artifacts."""
    if strategy not in _STRATEGIES:
        raise ValueError(f"unknown strategy {strategy!r}; expected one of sorted(_STRATEGIES)")
    if not bars:
        raise ValueError("backtest received no bars; pass a bars artifact with at least one row")
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in bars:
        grouped[str(row["instrument_id"])].append(dict(row))

    per_instrument = [_instrument(rows, strategy, params, costs, seed) for rows in grouped.values()]
    common = sorted(set.intersection(*(set(item["ts"]) for item in per_instrument)))
    warnings = [warning for item in per_instrument for warning in item["warnings"]]
    if any(len(item["ts"]) != len(common) for item in per_instrument):
        warnings.append(
            "instruments have different timestamp coverage; aligned to the intersection"
        )

    maps = [
        {
            "position": dict(zip(item["ts"], item["positions"], strict=True)),
            "net": dict(zip(item["ts"], item["net"], strict=True)),
            "gross": dict(zip(item["ts"], item["gross"], strict=True)),
            "cost": dict(zip(item["ts"], item["cost"], strict=True)),
            "change": dict(zip(item["ts"][1:], item["changes"], strict=True)),
            "instrument_id": item["instrument_id"],
        }
        for item in per_instrument
    ]
    count = len(maps)
    returns: list[float] = []
    turnover: list[float] = []
    portfolio_costs: list[float] = []
    for index, timestamp in enumerate(common):
        if index == 0:
            continue
        returns.append(sum(mapping["net"][timestamp] for mapping in maps) / count)
        turnover.append(sum(mapping["change"].get(timestamp, 0.0) for mapping in maps) / count)
        portfolio_costs.append(sum(mapping["cost"][timestamp] for mapping in maps) / count)
    return PortfolioRun(
        per_instrument=per_instrument,
        common=common,
        maps=maps,
        returns=returns,
        turnover=turnover,
        costs=portfolio_costs,
        warnings=warnings,
    )


def vector_backtest(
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
    if strategy not in _STRATEGIES:
        raise ValueError(f"unknown strategy {strategy!r}; expected one of sorted(_STRATEGIES)")
    if not bars:
        raise ValueError("backtest received no bars; pass a bars artifact with at least one row")
    options = dict(params or {})
    model = costs or CostModel()

    prepared = prepare_portfolio(bars, strategy=strategy, params=options, costs=model, seed=seed)
    per_instrument = prepared.per_instrument
    common = prepared.common
    maps = prepared.maps
    warnings = prepared.warnings
    portfolio_returns = prepared.returns
    turnover = prepared.turnover
    portfolio_costs = prepared.costs
    count = len(maps)
    if not maps:
        raise ValueError("backtest received no bars; pass a bars artifact with at least one row")

    equity_rows: list[dict[str, Any]] = []
    equity = 1.0
    equity_by_ts: dict[str, float] = {}
    for index, timestamp in enumerate(common):
        if index > 0:
            equity *= 1.0 + portfolio_returns[index - 1]
        equity_by_ts[timestamp] = equity
        exposure = sum(mapping["position"][timestamp] for mapping in maps) / count
        equity_rows.append(
            {
                "ts": timestamp,
                "equity": equity,
                "cash": equity * (1.0 - exposure),
                "gross": equity * exposure,
                "net": equity * exposure,
                "exposure": exposure,
            }
        )

    positions_rows: list[dict[str, Any]] = []
    for timestamp in common:
        for mapping in maps:
            weight = mapping["position"][timestamp] / count
            positions_rows.append(
                {
                    "ts": timestamp,
                    "instrument_id": mapping["instrument_id"],
                    "qty": mapping["position"][timestamp],
                    "notional": weight * equity_by_ts[timestamp],
                    "weight": weight,
                }
            )

    trades = sorted(
        (trade for item in per_instrument for trade in item["trades"]),
        key=lambda trade: (trade["ts"], trade["instrument_id"]),
    )

    metrics = summarise(
        portfolio_returns,
        annualisation,
        turnover=turnover,
        cost_returns=portfolio_costs,
        n_trials=n_trials,
    )
    metrics["n_trades"] = len(trades)
    metrics["avg_hold_days"] = 0.0

    kernel_lib = {"kernel": which()}
    kernel_hash = build_hash()
    if kernel_hash:
        kernel_lib["kernel_build_hash"] = kernel_hash
    provenance = Provenance(
        tool="backtest",
        args={
            "strategy": strategy,
            "params": options,
            "engine": "vector",
            "annualisation": annualisation,
            "seed": seed,
        },
        data_hash=data_hash,
        code_hash=_STRATEGY_HASH,
        lib=kernel_lib,
    )
    equity_artifact = write_table_artifact(store, equity_rows, name="equity", provenance=provenance)
    trades_artifact = write_table_artifact(store, trades, name="trades", provenance=provenance)
    positions_artifact = write_table_artifact(
        store, positions_rows, name="positions", provenance=provenance
    )

    return Result(
        run_id=store.run_id,
        strategy={"name": strategy, "params": options, "code_hash": _STRATEGY_HASH},
        spec={
            "symbols": sorted(mapping["instrument_id"] for mapping in maps),
            "start": common[0] if common else None,
            "end": common[-1] if common else None,
            "freq": freq,
            "engine": "vector",
            "seed": seed,
            "annualisation": annualisation,
            "costs": model.summary(),
            "kernel": which(),
            "kernel_build_hash": kernel_hash,
        },
        equity=equity_artifact.id,
        trades=trades_artifact.id,
        positions=positions_artifact.id,
        metrics=metrics,
        data_hash=data_hash,
        warnings=warnings,
    )
