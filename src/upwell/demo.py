"""``upwell demo``: offline, no keys, two backtests, one exit test."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

from upwell.mcp.toolbox import Toolbox

DEMO_START = "2019-01-02"
DEMO_END = "2024-12-31"
EQUITY_AS_OF = "2024-12-31T21:00:00Z"
CRYPTO_AS_OF = "2024-12-31T23:59:59Z"
LOOKBACK = 20

_SPARK = "▁▂▃▄▅▆▇█"


def sparkline(values: list[float], width: int = 48) -> str:
    if not values:
        return ""
    low, high = min(values), max(values)
    if high == low:
        return _SPARK[3] * min(len(values), width)
    step = max(1, len(values) // width)
    sampled = values[::step][:width]
    return "".join(
        _SPARK[min(len(_SPARK) - 1, int((value - low) / (high - low) * (len(_SPARK) - 1)))]
        for value in sampled
    )


def _pct(value: Any) -> str:
    return "n/a" if value is None else f"{float(value) * 100:+.2f}%"


def _num(value: Any) -> str:
    return "n/a" if value is None else f"{float(value):.2f}"


def run_demo(
    root: str | Path = ".",
    *,
    toolbox: Toolbox | None = None,
    out: Callable[[str], None] = print,
) -> dict[str, Any]:
    box = toolbox or Toolbox(root)
    box.open_run("upwell demo")
    results: list[dict[str, Any]] = []
    steps: list[dict[str, Any]] = []

    for symbol, as_of in (("SPY", EQUITY_AS_OF), ("BTC-USD", CRYPTO_AS_OF)):
        bars = box.bars([symbol], DEMO_START, DEMO_END, as_of)
        steps.append(
            {
                "tool": "bars",
                "args": {
                    "symbols": [symbol],
                    "start": DEMO_START,
                    "end": DEMO_END,
                    "as_of": as_of,
                },
                "sha256": bars["sha256"],
            }
        )
        backtest = box.backtest(bars["id"], params={"lookback": LOOKBACK})
        result = backtest["result"]
        outputs = {
            key: box.artifact(result[key], as_="meta")["sha256"]
            for key in ("equity", "trades", "positions")
        }
        steps.append(
            {
                "tool": "backtest",
                "args": {
                    "data": "$previous",
                    "strategy": "momentum",
                    "params": {"lookback": LOOKBACK},
                },
                "outputs": outputs,
                "metrics": result["metrics"],
            }
        )
        results.append({"symbol": symbol, "as_of": as_of, "bars": bars, "result": result})

    finished = box.finish("ok", steps=steps)

    out(f"upwell demo · {finished.run_id}")
    out("")
    for item in results:
        result = item["result"]
        metrics = result["metrics"]
        curve = [row["equity"] for row in box.artifact(result["equity"], as_="table")]
        out(
            f"{item['symbol']:<8} momentum({LOOKBACK}) · "
            f"annualisation {result['spec']['annualisation']} · "
            f"sharpe {_num(metrics['sharpe'])} · "
            f"cagr {_pct(metrics['cagr'])} · "
            f"max_dd {_pct(metrics['max_dd'])} · "
            f"cost_drag {_pct(metrics['cost_drag_ann'])}"
        )
        out(f"  {sparkline(curve)}")
        out("")
    out(f"repro: upwell repro {finished.run_id}")
    return {"run_id": finished.run_id, "results": results, "steps": steps}
