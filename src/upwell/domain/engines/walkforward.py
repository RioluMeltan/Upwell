"""Walk-forward: optimise in-sample, trade out-of-sample, stitch one OOS curve."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import product
from typing import Any

from upwell.domain.core.artifact import ArtifactStore
from upwell.domain.core.result import Result
from upwell.domain.core.tables import read_table_rows, write_table_artifact
from upwell.domain.engines.vector import prepare_portfolio, vector_backtest
from upwell.domain.quant.costs import CostModel
from upwell.domain.quant.metrics import summarise


@dataclass(frozen=True, slots=True)
class WalkforwardOutcome:
    result: Result
    windows: list[dict[str, Any]]
    n_trials: int


def _grid(
    param_space: Mapping[str, Sequence[Any]], limit: int = 200
) -> tuple[list[str], list[tuple[Any, ...]]]:
    keys = list(param_space)
    if not keys:
        raise ValueError("parameter grid is empty; provide at least one parameter value")
    values = []
    for key in keys:
        options = list(param_space[key])
        if not options:
            raise ValueError(f"param_space[{key!r}] is empty")
        values.append(options)
    return keys, list(product(*values))[:limit]


def walkforward_grid(
    bars: Sequence[dict[str, Any]],
    *,
    store: ArtifactStore,
    strategy: str = "momentum",
    param_space: Mapping[str, Sequence[Any]],
    windows: int = 4,
    costs: CostModel | None = None,
    annualisation: int = 252,
    seed: int = 8123,
    data_hash: str = "",
    freq: str = "1d",
) -> WalkforwardOutcome:
    if windows < 2:
        raise ValueError("walkforward has fewer than two windows; set windows to at least 2")
    keys, combos = _grid(param_space)
    model = costs or CostModel()
    days = sorted({str(row["ts"])[:10] for row in bars})
    if len(days) < (windows + 1) * 4:
        raise ValueError("not enough bars for the requested windows; add history or reduce windows")
    # One initial training block, then `windows` out-of-sample blocks.
    segments = windows + 1
    boundaries = [round(index * len(days) / segments) for index in range(segments + 1)]

    stitched_returns: list[float] = []
    stitched_turnover: list[float] = []
    stitched_costs: list[float] = []
    equity_rows: list[dict[str, Any]] = []
    trades_rows: list[dict[str, Any]] = []
    positions_rows: list[dict[str, Any]] = []
    window_info: list[dict[str, Any]] = []
    stitched_ts: list[str] = []
    equity = 1.0
    n_trials_total = len(combos) * windows

    for window in range(windows):
        first = boundaries[window + 1]
        last = boundaries[window + 2]
        if last <= first:
            continue
        test_start = days[first]
        test_end = days[last - 1]
        train_bars = [row for row in bars if str(row["ts"])[:10] < test_start]
        test_bars = [row for row in bars if test_start <= str(row["ts"])[:10] <= test_end]
        if len(train_bars) < 5 or len(test_bars) < 2:
            continue

        best_params: dict[str, Any] | None = None
        best_score = float("-inf")
        for combination in combos:
            params = dict(zip(keys, combination, strict=True))
            prepared = prepare_portfolio(
                train_bars, strategy=strategy, params=params, costs=model, seed=seed
            )
            score = summarise(prepared.returns, annualisation).get("sharpe")
            if score is not None and float(score) > best_score:
                best_score = float(score)
                best_params = params
        if best_params is None:
            best_params = dict(zip(keys, combos[0], strict=True))

        prepared_test = prepare_portfolio(
            test_bars, strategy=strategy, params=best_params, costs=model, seed=seed
        )
        window_result = vector_backtest(
            test_bars,
            store=store,
            strategy=strategy,
            params=best_params,
            costs=model,
            annualisation=annualisation,
            seed=seed,
            data_hash=data_hash,
            freq=freq,
            n_trials=n_trials_total,
        )
        trades_rows.extend(read_table_rows(store, window_result.trades))
        positions_rows.extend(read_table_rows(store, window_result.positions))
        test_days = sorted({str(row["ts"])[:10] for row in test_bars})
        for index, period in enumerate(prepared_test.returns):
            stitched_returns.append(period)
            stitched_turnover.append(
                prepared_test.turnover[index] if index < len(prepared_test.turnover) else 0.0
            )
            stitched_costs.append(
                prepared_test.costs[index] if index < len(prepared_test.costs) else 0.0
            )
            stitched_ts.append(test_days[index + 1] if index + 1 < len(test_days) else test_end)
            equity *= 1.0 + period
            equity_rows.append(
                {
                    "ts": stitched_ts[-1],
                    "equity": equity,
                    "cash": equity,
                    "gross": equity,
                    "net": equity,
                    "exposure": 0.0,
                }
            )
        window_info.append(
            {
                "window": window,
                "test_start": test_start,
                "test_end": test_end,
                "best_params": best_params,
                "in_sample_sharpe": best_score if best_score > float("-inf") else None,
                "oos_sharpe": window_result.metrics.get("sharpe"),
            }
        )

    if not stitched_returns:
        raise ValueError(
            "walkforward produced no out-of-sample periods; "
            "add history or reduce lookback/window size"
        )

    metrics = summarise(
        stitched_returns,
        annualisation,
        turnover=stitched_turnover,
        cost_returns=stitched_costs,
        n_trials=n_trials_total,
    )
    metrics["n_trades"] = len(trades_rows)
    metrics["avg_hold_days"] = 0.0
    equity_artifact = write_table_artifact(store, equity_rows, name="walkforward_equity")
    trades_artifact = write_table_artifact(store, trades_rows, name="walkforward_trades")
    positions_artifact = write_table_artifact(store, positions_rows, name="walkforward_positions")
    result = Result(
        run_id=store.run_id,
        strategy={
            "name": strategy,
            "params": window_info[-1]["best_params"],
            "code_hash": "walkforward",
        },
        spec={
            "engine": "walkforward",
            "windows": windows,
            "freq": freq,
            "seed": seed,
            "annualisation": annualisation,
            "costs": model.summary(),
            "window_detail": window_info,
        },
        equity=equity_artifact.id,
        trades=trades_artifact.id,
        positions=positions_artifact.id,
        metrics=metrics,
        data_hash=data_hash,
    )
    return WalkforwardOutcome(result=result, windows=window_info, n_trials=n_trials_total)
